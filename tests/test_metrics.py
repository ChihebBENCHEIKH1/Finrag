"""Golden tests for the metric definitions pre-registered in eval/protocol.md."""

import pytest

from finrag.eval import metrics


def test_span_coverage_boundary_60_percent():
    # chunk covers exactly 60% of the span -> gold (>= threshold)
    assert metrics.span_coverage(0, 60, 0, 100) == pytest.approx(0.60)
    # 59% -> below threshold
    assert metrics.span_coverage(0, 59, 0, 100) == pytest.approx(0.59)


def test_span_coverage_disjoint_and_contained():
    assert metrics.span_coverage(0, 10, 20, 30) == 0.0
    assert metrics.span_coverage(0, 100, 20, 30) == 1.0
    assert metrics.span_coverage(25, 100, 20, 30) == pytest.approx(0.5)
    assert metrics.span_coverage(0, 10, 5, 5) == 0.0  # empty span


CHUNKS = [
    {"chunk_id": "A-0000", "doc": "A", "char_start": 0, "char_end": 60},
    {"chunk_id": "A-0001", "doc": "A", "char_start": 50, "char_end": 160},
    {"chunk_id": "B-0000", "doc": "B", "char_start": 0, "char_end": 100},
]


def test_gold_chunk_ids_respects_doc_and_threshold():
    item = {"spans": [{"doc": "A", "char_start": 0, "char_end": 100}]}
    # A-0000 covers 60/100 = 60% (gold), A-0001 covers 50/100 = 50% (not),
    # B-0000 is another doc entirely.
    assert metrics.gold_chunk_ids(item, CHUNKS) == {"A-0000"}


def test_gold_chunk_ids_multiple_spans_union():
    item = {
        "spans": [
            {"doc": "A", "char_start": 0, "char_end": 40},     # inside A-0000
            {"doc": "B", "char_start": 10, "char_end": 20},    # inside B-0000
        ]
    }
    assert metrics.gold_chunk_ids(item, CHUNKS) == {"A-0000", "B-0000"}


def test_recall_precision_mrr():
    gold = {"c"}
    retrieved = ["a", "b", "c", "d", "e"]
    assert metrics.recall_at_k(retrieved, gold, 2) == 0.0
    assert metrics.recall_at_k(retrieved, gold, 3) == 1.0
    assert metrics.mrr_at_k(retrieved, gold, 10) == pytest.approx(1 / 3)
    assert metrics.mrr_at_k(["x", "y"], gold, 10) == 0.0
    assert metrics.precision_at_k(retrieved, {"a", "c"}, 5) == pytest.approx(2 / 5)


def test_citation_precision_dedupes_and_handles_empty():
    assert metrics.citation_precision(["a", "a", "b"], {"a"}) == pytest.approx(1 / 2)
    assert metrics.citation_precision([], {"a"}) is None
    assert metrics.citation_precision(["x"], {"a"}) == 0.0


def test_wilson_ci_known_value():
    lo, hi = metrics.wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)
    assert metrics.wilson_ci(0, 0) == (0.0, 1.0)


def test_canonical_abstain_is_frozen():
    # the exact string is part of the protocol; changing it breaks scoring
    assert metrics.CANONICAL_ABSTAIN == "I cannot answer this from the filings in this corpus."
