"""Trivial baselines (M1) — the floor every later system must beat.

Definitions are frozen in eval/protocol.md §6:
- bm25: BM25 over raw chunk texts, answer = full text of the top-1 chunk,
  cites that chunk, never abstains.
- noretrieval: always abstains with the canonical string.
"""

from __future__ import annotations

import bm25s

from finrag.eval.metrics import CANONICAL_ABSTAIN


class BM25Baseline:
    name = "bm25"

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.ids = [c["chunk_id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        self._tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
        self.bm25 = bm25s.BM25()
        self.bm25.index(self._tokens, show_progress=False)

    def retrieve(self, question: str, k: int) -> list[str]:
        q = bm25s.tokenize(question, stopwords="en", show_progress=False)
        idxs, _scores = self.bm25.retrieve(
            q, k=min(k, len(self.ids)), show_progress=False
        )
        return [self.ids[i] for i in idxs[0]]

    def answer(self, question: str, k: int) -> dict:
        top = self.retrieve(question, 1)
        text = next(c["text"] for c in self.chunks if c["chunk_id"] == top[0])
        return {"answer": text, "citations": [top[0]], "abstain": False}


class NoRetrievalBaseline:
    name = "noretrieval"

    def __init__(self, chunks: list[dict]):
        pass

    def retrieve(self, question: str, k: int) -> list[str]:
        return []

    def answer(self, question: str, k: int) -> dict:
        return {"answer": CANONICAL_ABSTAIN, "citations": [], "abstain": True}


_REGISTRY = {"bm25": BM25Baseline, "noretrieval": NoRetrievalBaseline}


def get(name: str, chunks: list[dict]):
    if name not in _REGISTRY:
        raise KeyError(f"unknown system '{name}'; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](chunks)
