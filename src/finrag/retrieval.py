"""Retrieval systems (M2) — dense, and BM25+dense fused with RRF.

The bar these have to clear is the M1 BM25 baseline on dev: recall@5 0.875,
MRR@10 0.7515. That is a strong floor, and deliberately so — lexical search
over 10-K filings is genuinely hard to beat, because financial questions tend
to quote the filing's own vocabulary ("effective tax rate", "remaining
performance obligations"). A hybrid that does not beat it is a hybrid that
should not ship, and the M2 report says so either way.

Exact search, not an ANN index. The corpus is 1,679 chunks × 384-d = 2.6 MB of
float32; a full matrix multiply is ~0.6 MFLOP per query and returns the true
top-k. FAISS `IndexFlatIP` would compute the identical result by the identical
method, and an approximate index (IVF/HNSW) only starts paying for itself
around 10^5-10^6 vectors, where it trades recall for latency we do not need to
buy. `_search` is the single place to swap should the corpus grow.
"""

from __future__ import annotations

import numpy as np

from finrag import embed
from finrag.baselines import BM25Baseline
from finrag.eval.metrics import CANONICAL_ABSTAIN

RRF_K = 60


def _search(matrix: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    """Exact top-k inner product. Both sides are L2-normalised, so this is cosine."""
    scores = matrix @ query
    k = min(k, scores.shape[0])
    # argpartition for the top-k, then sort just that slice.
    part = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in part[np.argsort(-scores[part])]]


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: list[dict], *, use_query_prefix: bool = True):
        self.chunks = chunks
        self.ids = [c["chunk_id"] for c in chunks]
        self.use_query_prefix = use_query_prefix
        self._emb = embed.shared()
        self.matrix = self._emb.encode([c["text"] for c in chunks], is_query=False)

    def retrieve(self, question: str, k: int) -> list[str]:
        q = self._emb.encode([question], is_query=self.use_query_prefix)[0]
        return [self.ids[i] for i in _search(self.matrix, q, k)]

    def answer(self, question: str, k: int) -> dict:
        top = self.retrieve(question, 1)
        text = next(c["text"] for c in self.chunks if c["chunk_id"] == top[0])
        return {"answer": text, "citations": [top[0]], "abstain": False}


class DenseNoPrefixRetriever(DenseRetriever):
    """Ablation: identical to `dense` minus BGE's query instruction prefix."""

    name = "dense_noprefix"

    def __init__(self, chunks: list[dict]):
        super().__init__(chunks, use_query_prefix=False)


class HybridRetriever:
    """Reciprocal Rank Fusion over the BM25 and dense rankings.

    RRF scores by rank rather than by score, so it needs no normalisation
    between two systems whose scores are not comparable (BM25 is unbounded,
    cosine is [-1, 1]). Score-level fusion would need a per-query calibration
    that is itself a tuned parameter; RRF has one constant, fixed at the
    canonical 60 and tuned on dev only if it is tuned at all.
    """

    name = "hybrid"

    def __init__(self, chunks: list[dict], *, rrf_k: int = RRF_K, depth: int = 50):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.depth = depth
        self.lexical = BM25Baseline(chunks)
        self.dense = DenseRetriever(chunks)

    def retrieve(self, question: str, k: int) -> list[str]:
        # Fuse over a deeper slice than k: a chunk ranked 30th by one system and
        # 2nd by the other should be reachable, which a depth of k would hide.
        depth = max(self.depth, k)
        rankings = [
            self.lexical.retrieve(question, depth),
            self.dense.retrieve(question, depth),
        ]
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, cid in enumerate(ranking, start=1):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
        # Ties broken by chunk_id so the ordering is deterministic across runs.
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [cid for cid, _ in ordered[:k]]

    def answer(self, question: str, k: int) -> dict:
        top = self.retrieve(question, 1)
        text = next(c["text"] for c in self.chunks if c["chunk_id"] == top[0])
        return {"answer": text, "citations": [top[0]], "abstain": False}


_REGISTRY = {
    "dense": DenseRetriever,
    "dense_noprefix": DenseNoPrefixRetriever,
    "hybrid": HybridRetriever,
}


def get(name: str, chunks: list[dict]):
    if name not in _REGISTRY:
        raise KeyError(f"unknown retriever '{name}'; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](chunks)


def known() -> list[str]:
    return sorted(_REGISTRY)


__all__ = ["DenseRetriever", "HybridRetriever", "get", "known", "CANONICAL_ABSTAIN"]
