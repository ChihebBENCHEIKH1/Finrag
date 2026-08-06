"""Metric definitions — the exact formulas pre-registered in eval/protocol.md.

Gold is char-offset spans in the canonical markdown, never chunk ids: a chunk
counts as gold for an item iff it covers >= 60% of at least one gold span.
That keeps every metric valid under any future chunker/retriever change.
"""

from __future__ import annotations

import math

COVERAGE_THRESHOLD = 0.60
CANONICAL_ABSTAIN = "I cannot answer this from the filings in this corpus."


def span_coverage(chunk_start: int, chunk_end: int, span_start: int, span_end: int) -> float:
    """Fraction of the span covered by the chunk (0 for empty spans)."""
    if span_end <= span_start:
        return 0.0
    overlap = min(chunk_end, span_end) - max(chunk_start, span_start)
    return max(0.0, overlap) / (span_end - span_start)


def gold_chunk_ids(item: dict, chunks: list[dict]) -> set[str]:
    """Chunks covering >= COVERAGE_THRESHOLD of any gold span (same doc)."""
    gold: set[str] = set()
    for span in item.get("spans", []):
        for c in chunks:
            if c["doc"] != span["doc"]:
                continue
            cov = span_coverage(c["char_start"], c["char_end"], span["char_start"], span["char_end"])
            if cov >= COVERAGE_THRESHOLD:
                gold.add(c["chunk_id"])
    return gold


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """1.0 if any top-k retrieved chunk is gold, else 0.0 (per item)."""
    return 1.0 if any(cid in gold for cid in retrieved[:k]) else 0.0


def precision_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    return sum(1 for cid in retrieved[:k] if cid in gold) / k


def mrr_at_k(retrieved: list[str], gold: set[str], k: int = 10) -> float:
    for rank, cid in enumerate(retrieved[:k], start=1):
        if cid in gold:
            return 1.0 / rank
    return 0.0


def citation_precision(cited: list[str], gold: set[str]) -> float | None:
    """|cited ∩ gold| / |cited|; None when nothing was cited."""
    if not cited:
        return None
    return sum(1 for c in set(cited) if c in gold) / len(set(cited))


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
