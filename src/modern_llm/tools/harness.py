"""Tool harness: dispatch, validation, capped retries, structured logs.

Implements the agent.md harness contract:
- timeouts and resource limits live in the executors (every call is bounded);
- inputs and outputs are validated; invalid input is rejected explicitly as a
  structured result, never raised through the caller;
- NO bare `except: pass` — every failure is logged with context and returned
  as a structured error result;
- retries are capped (small constant + backoff) and surface a terminal failure
  state — a failed tool call never silently re-fires forever;
- structured execution logs (tool name, argument summary, duration, outcome,
  error class) written as JSONL, machine-parseable;
- tool outputs re-entering a model context are truncated in exactly one place
  (results.truncate_for_context).

All executors and the doc store are optional dependencies of the harness:
construct with whatever subset the rollout worker needs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from modern_llm.tools.docstore import LocalDocumentStore
from modern_llm.tools.executors import PythonExecutor, SymPyExecutor
from modern_llm.tools.results import ExecutionResult, RetrievalResult, SymPyResult

MAX_ARG_SUMMARY_CHARS = 200
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_S = 0.5


def _args_summary(kwargs: Dict[str, Any]) -> str:
    """One-line truncated argument digest for the structured log."""
    try:
        payload = json.dumps(kwargs, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        payload = str(kwargs)
    if len(payload) > MAX_ARG_SUMMARY_CHARS:
        payload = payload[:MAX_ARG_SUMMARY_CHARS] + "...[truncated]"
    return payload


class ToolHarness:
    """Dispatch tool calls with validation, capped retries, and JSONL logs.

    Example:
        harness = ToolHarness(
            executor=PythonExecutor(timeout_s=5),
            sympy=SymPyExecutor(timeout_s=5),
            docstore=LocalDocumentStore(path=...),
            log_path="experiments/logs/tool_calls.jsonl",
        )
        result = harness.call("python_exec", code="print(1+1)")
        result.ok and result.value == "2"
    """

    def __init__(
        self,
        executor: Optional[PythonExecutor] = None,
        sympy: Optional[SymPyExecutor] = None,
        docstore: Optional[LocalDocumentStore] = None,
        log_path: Optional[str | Path] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_s: float = DEFAULT_BACKOFF_S,
    ) -> None:
        self.executor = executor
        self.sympy = sympy
        self.docstore = docstore
        self.log_path = Path(log_path) if log_path else None
        self.max_retries = max(int(max_retries), 0)
        self.backoff_s = max(float(backoff_s), 0.0)
        self._registry: Dict[str, Callable[..., Any]] = {
            "python_exec": self._call_python,
            "sympy_eval": self._call_sympy_evaluate,
            "sympy_simplify": self._call_sympy_simplify,
            "sympy_solve": self._call_sympy_solve,
        }
        if docstore is not None:
            self._registry["doc_search"] = self._call_doc_search
            self._registry["doc_add"] = self._call_doc_add

    # ------------------------------------------------------------ dispatch

    def call(self, tool: str, **kwargs) -> Any:
        """Call a registered tool by name; never raises through the caller.

        Unknown tools and missing required arguments are returned as
        structured ExecutionResults with error_class="Validation", so an RL
        rollout or agent loop can branch on result.ok / result.error_class
        without exception plumbing.
        """
        started = time.monotonic()
        if tool not in self._registry:
            result = ExecutionResult(
                tool=tool, ok=False, error_class="Validation",
                stderr=f"unknown tool {tool!r}; known: {sorted(self._registry)}",
            )
            self._log(result, kwargs)
            return result

        max_retries = self._resolve_retries(tool, kwargs)
        result = None
        attempt = 0
        for attempt in range(max_retries + 1):
            result = self._safe_call(self._registry[tool], kwargs, tool)
            if result.ok:
                break
            error_class = result.error_class
            # Only TRANSIENT failures are retried (NonZeroExit/Internal).
            # Deterministic classes (Timeout, Validation, ParseError,
            # Unsupported) would fail identically on re-fire — agent.md: a
            # failed tool call must never silently re-fire forever.
            if attempt < max_retries and error_class in {"NonZeroExit", "Internal"}:
                if self.backoff_s:
                    time.sleep(self.backoff_s * (attempt + 1))
                continue
            if attempt > 0:
                # Terminal state marker: the retry budget was consumed. The
                # underlying cause stays in stderr and the structured log.
                result.error_class = "TerminalFailure"
            break
        self._log(result, kwargs, attempt=attempt + 1)
        return result

    def _resolve_retries(self, tool: str, kwargs: Dict[str, Any]) -> int:
        # Validation-type failures are deterministic (same input -> same
        # failure); only retry transient execution errors.
        if tool == "python_exec" and isinstance(kwargs.get("code"), str):
            validate = getattr(self.executor, "_validate", None) if self.executor else None
            if validate is not None and validate(kwargs["code"]) is not None:
                return 0
        return self.max_retries

    def _safe_call(self, fn: Callable[..., Any], kwargs: Dict[str, Any], tool: str) -> Any:
        try:
            return fn(**kwargs)
        except TypeError as exc:
            # Missing/extra required argument: explicit structured rejection.
            return ExecutionResult(
                tool=tool, ok=False, error_class="Validation",
                stderr=f"invalid arguments for {tool}: {exc}",
            )
        except (ValueError, KeyError) as exc:
            return ExecutionResult(
                tool=tool, ok=False, error_class="Validation",
                stderr=f"{type(exc).__name__}: {exc}",
            )

    # ------------------------------------------------------- tool wrappers

    def _call_python(self, code: str) -> ExecutionResult:
        if self.executor is None:
            return ExecutionResult(tool="python_exec", ok=False, error_class="Internal",
                                   stderr="no executor configured")
        return self.executor.run(code)

    def _sympy_mode(self, mode: str, expr: str, var: str) -> SymPyResult:
        if self.sympy is None:
            return SymPyResult(tool=f"sympy_{mode}", ok=False, error_class="Internal",
                               error_message="no sympy executor configured")
        if mode == "evalf":
            return self.sympy.evaluate(expr)
        if mode == "simplify":
            return self.sympy.simplify(expr)
        return self.sympy.solve(expr, var=var)

    def _call_sympy_evaluate(self, expr: str) -> SymPyResult:
        return self._sympy_mode("evalf", expr, "x")

    def _call_sympy_simplify(self, expr: str) -> SymPyResult:
        return self._sympy_mode("simplify", expr, "x")

    def _call_sympy_solve(self, expr: str, var: str = "x") -> SymPyResult:
        return self._sympy_mode("solve", expr, var)

    def _call_doc_search(self, query: str, top_k: int = 3) -> RetrievalResult:
        assert self.docstore is not None
        return self.docstore.search(query, top_k=top_k)

    def _call_doc_add(self, title: str, text: str) -> ExecutionResult:
        assert self.docstore is not None
        doc_id = self.docstore.add_document(title, text)
        # Structured result (never a raw dict) so call() can log/branch
        # uniformly on .ok / .error_class; the doc id rides in value.
        return ExecutionResult(tool="doc_add", ok=True, value=doc_id)

    # -------------------------------------------------------------- logging

    def _log(self, result: Any, kwargs: Dict[str, Any], attempt: int = 1) -> None:
        """Append one machine-parseable record per tool call (never crashes the call)."""
        if self.log_path is None:
            return
        try:
            record = {
                "ts": time.time(),
                "tool": getattr(result, "tool", "?"),
                "args": _args_summary(kwargs),
                "duration_s": round(getattr(result, "duration_s", 0.0), 4),
                "ok": bool(getattr(result, "ok", False)),
                "error_class": getattr(result, "error_class", None),
                "attempt": attempt,
            }
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - logging must never break tool calls
            pass

    def log_tail(self, n: int = 10) -> list:
        """Read the last n structured records (debugging helper)."""
        if self.log_path is None or not self.log_path.exists():
            return []
        records = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records[-n:]
