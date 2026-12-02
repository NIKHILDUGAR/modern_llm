"""modern_llm tool harness: sandboxed Python/SymPy execution + local doc store.

Submodules (import the package to pull in everything):
- results:    ExecutionResult / SymPyResult / RetrievalResult structured records
- executors:  PythonExecutor, SymPyExecutor (subprocess sandbox, rlimits, timeouts)
- docstore:   LocalDocumentStore (JSONL-backed keyword retrieval)
- harness:    ToolHarness (dispatch, validation, capped retries, JSONL logs)

The harness never raises through the caller: every outcome — success,
validation rejection, timeout, terminal retry failure — is a structured
result object with `ok` and `error_class` fields (agent.md harness rules).
"""

from __future__ import annotations

from modern_llm.tools.docstore import LocalDocumentStore
from modern_llm.tools.executors import PythonExecutor, SymPyExecutor
from modern_llm.tools.harness import ToolHarness
from modern_llm.tools.results import (
    DocHit,
    ExecutionResult,
    MAX_RESULT_CHARS,
    RetrievalResult,
    SymPyResult,
    truncate_for_context,
)

__all__ = [
    "DocHit",
    "ExecutionResult",
    "LocalDocumentStore",
    "MAX_RESULT_CHARS",
    "PythonExecutor",
    "RetrievalResult",
    "SymPyExecutor",
    "SymPyResult",
    "ToolHarness",
    "truncate_for_context",
]
