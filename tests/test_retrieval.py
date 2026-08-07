"""Retriever unit tests.

The fusion maths and the ranking contract are tested without loading the
embedding model: a fake dense retriever lets RRF be checked against numbers
worked out by hand, which is the part that can be silently wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from finrag import retrieval


CHUNKS = [
    {"chunk_id": f"c{i}", "text": t}
    for i, t in enumerate(
        [
            "effective tax rate was 16.2 percent for fiscal 2024",
            "remaining performance obligations totalled 17.6 billion",
            "the company repurchased 95 billion of common stock",
            "net sales increased 2 percent year over year",
            "cash and cash equivalents were 29.9 billion",
        ]
    )
]


class FakeRanker:
    """Returns a fixed ranking, so fusion can be checked against hand maths."""

    def __init__(self, order: list[str]):
        self.order = order

    def retrieve(self, question: str, k: int) -> list[str]:
        return self.order[:k]


def _hybrid_with(lex: list[str], dense: list[str], rrf_k: int = 60):
    h = retrieval.HybridRetriever.__new__(retrieval.HybridRetriever)
    h.chunks = CHUNKS
    h.rrf_k = rrf_k
    h.depth = 50
    h.lexical = FakeRanker(lex)
    h.dense = FakeRanker(dense)
    return h


def test_rrf_matches_hand_computed_scores():
    # c2 is 2nd in both; c0 is 1st lexically and absent from dense.
    h = _hybrid_with(lex=["c0", "c2", "c3"], dense=["c1", "c2", "c4"])
    got = h.retrieve("q", 5)
    c2 = 1 / 61 + 1 / 62          # 0.032655
    c0 = 1 / 61                    # 0.016393
    assert c2 > c0
    # Agreed-on-by-both beats 1st-place-in-one — the entire point of fusion.
    assert got[0] == "c2"
    assert set(got[1:3]) == {"c0", "c1"}


def test_rrf_is_deterministic_under_ties():
    # c0 and c1 both sit at rank 1 in exactly one list: a genuine tie.
    h = _hybrid_with(lex=["c0", "c9"], dense=["c1", "c8"])
    first = h.retrieve("q", 4)
    for _ in range(5):
        assert h.retrieve("q", 4) == first
    assert first[:2] == ["c0", "c1"]  # tie broken by chunk_id, not dict order


def test_retrieve_respects_k():
    h = _hybrid_with(lex=["c0", "c1", "c2"], dense=["c3", "c4", "c0"])
    assert len(h.retrieve("q", 2)) == 2
    assert len(h.retrieve("q", 99)) == 5  # only 5 distinct ids exist


def test_search_returns_exact_topk_in_order():
    rng = np.random.default_rng(0)
    mat = rng.normal(size=(50, 8)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    q = mat[7]
    got = retrieval._search(mat, q, 5)
    want = list(np.argsort(-(mat @ q))[:5])
    assert got == [int(i) for i in want]
    assert got[0] == 7  # a vector is its own nearest neighbour


def test_unknown_retriever_names_are_rejected():
    with pytest.raises(KeyError):
        retrieval.get("nope", CHUNKS)


def test_registry_lists_the_three_m2_systems():
    assert retrieval.known() == ["dense", "dense_noprefix", "hybrid"]
