"""Sandboxed Python and SymPy executors (agent.md harness rules).

Sandbox contract for EVERY execution:
- subprocess isolation (fresh interpreter, never exec-in-process);
- wall-clock timeout via subprocess timeout + SIGKILL;
- resource rlimits via preexec_fn: CPU time, address space, file size, and a
  process-count cap (fork bombs);
- output capping (stdout/stderr truncated before re-entering any context);
- restricted environment: no credentials/env vars forwarded, working directory
  pinned to a designated scratch dir, and tool code may only write inside it
  (enforced by RLIMIT_FSIZE + cwd convention; full network isolation would
  require namespaces, documented as best-effort here — the executor env is
  stripped so tokens/API keys never leak into tool processes).
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from modern_llm.tools.results import ExecutionResult, SymPyResult, truncate_for_context

MAX_CODE_CHARS = 64_000        # tool-input size cap (validation)
MAX_STREAM_CHARS = 100_000     # raw stdout cap read from the subprocess


def _apply_rlimits(memory_mb: int, cpu_seconds: int, file_mb: int = 8):
    """Child-side rlimits (runs inside the forked subprocess via preexec_fn)."""

    def apply() -> None:  # pragma: no cover - executes in the child
        mem = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_mb * 1024 * 1024,) * 2)
        # Cap process count so fork bombs die fast (RLIMIT_NPROC is per-user on
        # Linux; a small cap still stops runaway subprocess spawning).
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        except (ValueError, OSError):
            pass  # some containers disallow tightening NPROC

    return apply


def _sandbox_env() -> dict:
    """Minimal environment for tool subprocesses — nothing inherited.

    Prevents accidental credential/API-key leakage into tool processes
    (agent.md: never commit or leak credentials) and removes network proxy /
    auth variables by default.
    """
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tempfile.gettempdir(),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }


class PythonExecutor:
    """Run untrusted Python snippets in an isolated subprocess.

    Example:
        ex = PythonExecutor(timeout_s=10, memory_mb=512)
        result = ex.run("print(sum(range(101)))")
        result.ok, result.value  # True, "5050"
    """

    tool = "python_exec"

    def __init__(
        self,
        timeout_s: float = 10.0,
        memory_mb: int = 512,
        max_result_chars: int = 2000,
        scratch_dir: Optional[str | Path] = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if memory_mb < 64:
            raise ValueError("memory_mb must be at least 64 for interpreter startup")
        self.timeout_s = float(timeout_s)
        self.memory_mb = int(memory_mb)
        self.max_result_chars = int(max_result_chars)
        self.scratch_dir = Path(scratch_dir) if scratch_dir else Path(tempfile.mkdtemp(prefix="mlm_tools_"))
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    def _validate(self, code: str) -> Optional[str]:
        """Return an error class when the input must be rejected outright."""
        if not isinstance(code, str):
            return "Validation"
        if not code.strip():
            return "Validation"
        if len(code) > MAX_CODE_CHARS:
            return "Validation"
        return None

    def run(self, code: str) -> ExecutionResult:
        started = time.monotonic()
        result = ExecutionResult(tool=self.tool, ok=False)

        err = self._validate(code)
        if err is not None:
            result.error_class = err
            result.stderr = f"rejected tool input: invalid code payload ({err})"
            result.duration_s = time.monotonic() - started
            return result

        script = self.scratch_dir / f"exec_{os.getpid()}_{int(time.monotonic() * 1e6)}.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                cwd=str(self.scratch_dir),
                env=_sandbox_env(),
                preexec_fn=_apply_rlimits(self.memory_mb, max(int(self.timeout_s) + 5, 10)),
            )
            result.exit_code = proc.returncode
            result.stdout = proc.stdout[:MAX_STREAM_CHARS]
            result.stderr = proc.stderr[:MAX_STREAM_CHARS]
            if proc.returncode == 0:
                result.ok = True
                result.value, result.truncated = truncate_for_context(
                    proc.stdout.strip() or None, self.max_result_chars
                )
            else:
                result.error_class = "NonZeroExit"
        except subprocess.TimeoutExpired as exc:
            result.error_class = "Timeout"
            result.stderr = f"execution exceeded {self.timeout_s}s wall clock"
            if exc.stdout:
                result.stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else exc.stdout
        except Exception as exc:  # noqa: BLE001 - structured failure, never raise through
            result.error_class = "Internal"
            result.stderr = f"{type(exc).__name__}: {exc}"

        finally:
            script.unlink(missing_ok=True)
            result.duration_s = time.monotonic() - started

        return result


# SymPy execution happens in the same sandbox; the child script below performs
# exactly one whitelisted operation on one expression and prints JSON.
_SYMPY_CHILD_TEMPLATE = '''
import json, sys
import sympy

payload = json.loads(sys.stdin.read())
expr_text = payload["expr"]
mode = payload["mode"]
var_text = payload.get("var", "x")
try:
    var = sympy.Symbol(var_text) if var_text else None
    expr = sympy.sympify(expr_text, rational=True)
    if mode == "evalf":
        value = str(expr.evalf(10))
    elif mode == "simplify":
        value = str(sympy.simplify(expr))
    elif mode == "solve":
        roots = sympy.solve(expr, var)
        value = json.dumps([str(r) for r in roots])
    else:
        print(json.dumps({"ok": False, "error_class": "Unsupported",
                          "error_message": f"unknown mode {mode}"}))
        sys.exit(0)
    print(json.dumps({"ok": True, "value": value}))
except Exception as exc:
    print(json.dumps({"ok": False, "error_class": "ParseError",
                      "error_message": f"{type(exc).__name__}: {exc}"}))
'''


class SymPyExecutor:
    """Evaluate / simplify / solve symbolic expressions via SymPy, sandboxed.

    Example:
        ex = SymPyExecutor(timeout_s=10)
        r = ex.solve("x**2 - 4", var="x")   # value: '[-2, 2]'
        r = ex.evaluate("1/3")              # value: '0.3333333333'
    """

    tool = "sympy_eval"
    MODES = ("evalf", "simplify", "solve")

    def __init__(
        self,
        timeout_s: float = 10.0,
        memory_mb: int = 512,
        max_result_chars: int = 2000,
        scratch_dir: Optional[str | Path] = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.timeout_s = float(timeout_s)
        self.memory_mb = int(memory_mb)
        self.max_result_chars = int(max_result_chars)
        self.scratch_dir = Path(scratch_dir) if scratch_dir else Path(tempfile.mkdtemp(prefix="mlm_sympy_"))
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self._child = self.scratch_dir / "_sympy_child.py"
        self._child.write_text(_SYMPY_CHILD_TEMPLATE, encoding="utf-8")

    def _validate(self, expr: str, mode: str, var: str) -> Optional[str]:
        if not isinstance(expr, str) or not expr.strip():
            return "Validation"
        if len(expr) > MAX_CODE_CHARS:
            return "Validation"
        if mode not in self.MODES:
            return "Unsupported"
        if mode == "solve" and (not isinstance(var, str) or not var.isidentifier()):
            return "Validation"
        return None

    def _run_mode(self, expr: str, mode: str, var: str) -> SymPyResult:
        started = time.monotonic()
        result = SymPyResult(tool=self.tool)

        err = self._validate(expr, mode, var)
        if err is not None:
            result.error_class = err
            result.error_message = f"rejected tool input ({err})"
            result.duration_s = time.monotonic() - started
            return result

        try:
            proc = subprocess.run(
                [sys.executable, str(self._child)],
                input=json.dumps({"expr": expr, "mode": mode, "var": var}),
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                cwd=str(self.scratch_dir),
                env=_sandbox_env(),
                preexec_fn=_apply_rlimits(self.memory_mb, max(int(self.timeout_s) + 5, 10)),
            )
            payload = None
            for line in reversed(proc.stdout.strip().splitlines()):
                if line.startswith("{"):
                    payload = json.loads(line)
                    break
            if payload is None:
                result.error_class = "Internal"
                result.error_message = (proc.stderr or "no output")[:500]
            elif payload.get("ok"):
                result.ok = True
                result.value, result.truncated = truncate_for_context(
                    payload.get("value"), self.max_result_chars
                )
            else:
                result.error_class = payload.get("error_class", "Internal")
                result.error_message = payload.get("error_message")
        except subprocess.TimeoutExpired:
            result.error_class = "Timeout"
            result.error_message = f"sympy execution exceeded {self.timeout_s}s wall clock"
        except Exception as exc:  # noqa: BLE001 - structured failure, never raise through
            result.error_class = "Internal"
            result.error_message = f"{type(exc).__name__}: {exc}"

        result.duration_s = time.monotonic() - started
        return result

    def evaluate(self, expr: str) -> SymPyResult:
        """Numeric evaluation: expr.evalf(10) (e.g. '1/3' -> '0.3333333333')."""
        return self._run_mode(expr, "evalf", "x")

    def simplify(self, expr: str) -> SymPyResult:
        """Symbolic simplification (e.g. '(x**2 - 1)/(x - 1)' -> 'x + 1')."""
        return self._run_mode(expr, "simplify", "x")

    def solve(self, expr: str, var: str = "x") -> SymPyResult:
        """Solve expr == 0 for var (e.g. 'x**2 - 4' -> '[-2, 2]')."""
        return self._run_mode(expr, "solve", var)
