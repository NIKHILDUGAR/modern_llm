"""Structured result objects shared by every tool (agent.md harness rules:
"a harness tool should return a structured result object (see ExecutionResult /
SymPyResult) rather than raising through the caller").

Everything returned to a model context is truncated to `MAX_RESULT_CHARS`
(Toolformer convention: tool outputs re-entering a model context must be
truncated) and carries machine-checkable outcome fields (ok, error_class) so
downstream code never parses free text to decide what happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


# Tool outputs re-entering a model context are truncated (Toolformer
# convention); the full output stays in the structured log for debugging.
MAX_RESULT_CHARS = 2000


@dataclass
class ExecutionResult:
    """Outcome of a sandboxed Python (or generic subprocess) tool call."""

    tool: str
    ok: bool
    value: Optional[str] = None        # truncated stdout, for model context
    stdout: str = ""
    stderr: str = ""
    exit_code: Optional[int] = None
    duration_s: float = 0.0
    error_class: Optional[str] = None  # Timeout | Rlimit | NonZeroExit | Validation | Internal
    truncated: bool = False

    def summary(self) -> str:
        return (
            f"ok={self.ok} tool={self.tool} duration={self.duration_s:.2f}s "
            f"error_class={self.error_class}"
        )


@dataclass
class SymPyResult:
    """Outcome of a symbolic-math (SymPy) tool call."""

    tool: str = "sympy_eval"
    ok: bool = False
    value: Optional[str] = None        # truncated result string, for model context
    error_class: Optional[str] = None  # Timeout | ParseError | Unsupported | Internal
    error_message: Optional[str] = None
    duration_s: float = 0.0
    truncated: bool = False

    def summary(self) -> str:
        return (
            f"ok={self.ok} tool={self.tool} duration={self.duration_s:.2f}s "
            f"error_class={self.error_class}"
        )


@dataclass
class DocHit:
    """One retrieved document snippet (already truncated for model context)."""

    doc_id: str
    title: str
    score: float
    snippet: str
    truncated: bool = False


@dataclass
class RetrievalResult:
    """Outcome of a local document store lookup."""

    tool: str = "doc_search"
    ok: bool = False
    query: str = ""
    hits: List[DocHit] = field(default_factory=list)
    error_class: Optional[str] = None
    duration_s: float = 0.0

    def summary(self) -> str:
        top = f"{self.hits[0].doc_id}:{self.hits[0].score:.2f}" if self.hits else "none"
        return (
            f"ok={self.ok} tool={self.tool} query={self.query[:40]!r} "
            f"top_hit={top} error_class={self.error_class}"
        )


def truncate_for_context(text: Optional[str], max_chars: int = MAX_RESULT_CHARS) -> tuple:
    """Truncate tool output for model context; returns (text, truncated_flag).

    Single truncation point (agent.md: tool outputs parsed in exactly one
    place) — every result type funnels its user-facing payload through here.
    """
    if text is None:
        return None, False
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars] + f"\n...[truncated {len(text) - max_chars} chars]", True
