"""Local document store with keyword retrieval (Toolformer-style tool).

Pure-stdlib JSONL-backed store over small curated documents (no network, no
embedding model needed at this scale): retrieval scores query terms against
the index using a TF-IDF-lite scheme with snippet truncation for model
context (agent.md: outputs re-entering a context are truncated).
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from modern_llm.tools.results import DocHit, RetrievalResult, truncate_for_context

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "with", "as", "at", "by", "it", "this", "that",
}


def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class LocalDocumentStore:
    """Append-only document store with keyword search and JSONL persistence.

    Example:
        store = LocalDocumentStore(path="data/tool_docs/docs.jsonl")
        doc_id = store.add_document("RoPE", "Rotary positional embeddings ...")
        result = store.search("rotary embeddings", top_k=3)
        result.hits[0].doc_id == doc_id
    """

    tool = "doc_search"

    def __init__(
        self,
        path: Optional[str | Path] = None,
        max_snippet_chars: int = 400,
        max_doc_chars: int = 50_000,
    ) -> None:
        self.path = Path(path) if path else None
        self.max_snippet_chars = int(max_snippet_chars)
        self.max_doc_chars = int(max_doc_chars)
        self._docs: Dict[str, Dict] = {}
        if self.path and self.path.exists():
            self._load()

    # ------------------------------------------------------------ mutation

    def add_document(self, title: str, text: str, doc_id: Optional[str] = None) -> str:
        """Add a document; returns its id. Oversized text is rejected loudly."""
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a non-empty string")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if len(text) > self.max_doc_chars:
            raise ValueError(
                f"document exceeds max_doc_chars ({self.max_doc_chars}); "
                "split it before adding"
            )
        doc_id = doc_id or uuid.uuid4().hex[:10]
        self._docs[doc_id] = {"id": doc_id, "title": title.strip(), "text": text.strip()}
        if self.path:
            self._persist_append(self._docs[doc_id])
        return doc_id

    def __len__(self) -> int:
        return len(self._docs)

    def get(self, doc_id: str) -> Optional[Dict]:
        return self._docs.get(doc_id)

    # ------------------------------------------------------------ retrieval

    def search(self, query: str, top_k: int = 3) -> RetrievalResult:
        """TF-IDF-lite keyword retrieval.

        Pre:  query non-empty; top_k >= 1.
        Post: RetrievalResult with up to top_k hits ranked by
              sum over query terms of idf(t) * tf(t, doc), where tf is capped
              at 3 occurrences (diminishing returns) and snippets are
              truncated to max_snippet_chars for model context.
        """
        started = time.monotonic()
        result = RetrievalResult(tool=self.tool, query=query)
        if not isinstance(query, str) or not query.strip():
            result.error_class = "Validation"
            result.duration_s = time.monotonic() - started
            return result
        if not self._docs:
            result.duration_s = time.monotonic() - started
            return result  # ok=False but not an error: empty store, zero hits

        query_terms = _tokenize(query)
        if not query_terms:
            result.error_class = "Validation"
            result.duration_s = time.monotonic() - started
            return result

        n_docs = len(self._docs)
        doc_tokens = {d_id: _tokenize(d["title"] + " " + d["text"]) for d_id, d in self._docs.items()}
        df: Dict[str, int] = {}
        for tokens in doc_tokens.values():
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        scored: List[Tuple[str, float]] = []
        for d_id, tokens in doc_tokens.items():
            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = min(tf.get(t, 0) + 1, 3)
            score = 0.0
            for term in query_terms:
                if term in tf and df.get(term):
                    idf = math.log(n_docs / df[term]) + 1.0
                    score += idf * tf[term]
            if score > 0.0:
                scored.append((d_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)

        for d_id, score in scored[: max(top_k, 1)]:
            doc = self._docs[d_id]
            snippet, truncated = truncate_for_context(
                doc["text"], self.max_snippet_chars
            )
            result.hits.append(
                DocHit(
                    doc_id=d_id,
                    title=doc["title"],
                    score=round(score, 4),
                    snippet=snippet,
                    truncated=truncated,
                )
            )
        result.ok = bool(result.hits)
        result.duration_s = time.monotonic() - started
        return result

    # ---------------------------------------------------------- persistence

    def _persist_append(self, doc: Dict) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    def _load(self) -> None:
        assert self.path is not None
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue  # skip corrupt lines rather than failing the store
                self._docs[doc["id"]] = doc

    def flush(self) -> None:
        """Rewrite the full store (used after programmatic bulk adds)."""
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            for doc in self._docs.values():
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
