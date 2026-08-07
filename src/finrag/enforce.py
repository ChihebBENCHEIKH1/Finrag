"""Deterministic guardrail engine. Pure stdlib, no model, no network, no cost.

The contract is *post-hoc*: every gate recomputes its outcome from the answer
text and the retrieved chunks. Nothing here trusts the model's self-assessment
— `confidence` is recorded and never acted on, because a model that will invent
a revenue figure will equally happily report 0.95 confidence in it.

Gates, in order:

  G1  schema      required keys with correct types
  G2  citations   every cited chunk_id exists in the retrieved set
  G3  numerics    every number in the answer appears in a cited chunk, matched
                  at 3 significant figures after normalisation
  G4  abstention  abstain=true implies the canonical string; and a top-hit
                  similarity below the floor forces abstention
  G5  overlap     content-word overlap with cited chunks below threshold means
                  the answer is off-topic, so downgrade it to abstention

Verdicts are `pass | repaired | blocked` plus reason codes. Callers retry once
on `blocked` and abstain if the retry also blocks.

G3 is the load-bearing one and it is deliberately strict: it blocks *derived*
figures (YoY deltas, ratios, per-share arithmetic) because they cannot be found
verbatim in a chunk. The generation prompt therefore instructs the model to
quote figures as filed. That strictness has a cost, so G3 is reported
two-sided — what it misses AND what it wrongly blocks — rather than only
advertising its catches. A guardrail that reports only its catches is half a
metric.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CANONICAL_ABSTAIN = "I cannot answer this from the filings in this corpus."

# Frozen before the test peeks. Tuned on dev only; see eval/protocol.md.
SIGFIGS = 3
SIM_FLOOR = 0.30
OVERLAP_MIN = 0.20

PASS, REPAIRED, BLOCKED = "pass", "repaired", "blocked"

_SCALE = {
    "trillion": 1e12, "trillions": 1e12,
    "billion": 1e9, "billions": 1e9,
    "million": 1e6, "millions": 1e6,
    "thousand": 1e3, "thousands": 1e3,
}

# A number, optionally preceded by $ and followed by % or a scale word.
_NUM_RE = re.compile(
    r"\$?\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(%|percent|trillions?|billions?|millions?|thousands?)?",
    re.IGNORECASE,
)

_STOPWORDS = frozenset("""
a an the and or but if of to in on at by for with from as is are was were be been
being it its this that these those there their they we our you your he she his her
not no nor so than then thus which who whom whose what when where how why can could
may might must shall should will would do does did done have has had having about
into over under between during per each other more most less least such same own
""".split())

_WORD_RE = re.compile(r"[a-z][a-z0-9\-]{2,}")


def _sigfig(value: float, digits: int = SIGFIGS) -> float:
    """Round to N significant figures. 16.234% and 16.2% must compare equal."""
    if value == 0:
        return 0.0
    from math import floor, log10

    return round(value, -int(floor(log10(abs(value)))) + (digits - 1))


def extract_numbers(text: str) -> list[float]:
    """Every numeric quantity in `text`, normalised to a plain magnitude.

    '$1,234.5 million' -> 1.2345e9; '16.2%' -> 16.2. Percentages keep their
    face value rather than becoming 0.162: the filings write them as percents
    and matching is against filing text.
    """
    out: list[float] = []
    for m in _NUM_RE.finditer(text):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        if suffix in _SCALE:
            val *= _SCALE[suffix]
        out.append(val)
    return out


def _grounded(value: float, corpus_values: set[float]) -> bool:
    return _sigfig(value) in corpus_values


def content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


@dataclass
class Verdict:
    verdict: str = PASS
    reasons: list[str] = field(default_factory=list)
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    abstain: bool = False

    @property
    def ok(self) -> bool:
        return self.verdict != BLOCKED

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "answer": self.answer,
            "citations": list(self.citations),
            "abstain": self.abstain,
        }


def _abstained(reasons: list[str]) -> Verdict:
    return Verdict(REPAIRED, reasons, CANONICAL_ABSTAIN, [], True)


def enforce(
    payload: dict,
    retrieved: list[str],
    chunk_text: dict[str, str],
    *,
    top_similarity: float | None = None,
    sim_floor: float = SIM_FLOOR,
    overlap_min: float = OVERLAP_MIN,
) -> Verdict:
    """Apply G1-G5 to one model payload. Never raises on malformed input."""
    reasons: list[str] = []

    # -- G1: schema ---------------------------------------------------------
    if not isinstance(payload, dict):
        return Verdict(BLOCKED, ["G1:not_an_object"], "", [], False)
    missing = [k for k in ("answer", "citations", "abstain") if k not in payload]
    if missing:
        return Verdict(BLOCKED, [f"G1:missing_keys:{','.join(sorted(missing))}"], "", [], False)
    answer, cites, abstain = payload["answer"], payload["citations"], payload["abstain"]
    if not isinstance(answer, str):
        return Verdict(BLOCKED, ["G1:answer_not_string"], "", [], False)
    if not isinstance(abstain, bool):
        return Verdict(BLOCKED, ["G1:abstain_not_bool"], "", [], False)
    if not isinstance(cites, list) or any(not isinstance(c, str) for c in cites):
        return Verdict(BLOCKED, ["G1:citations_not_string_list"], "", [], False)

    # -- G4a: a declared abstention is normalised to the canonical string ----
    # Checked before the grounding gates: an abstention has no figures to
    # ground, and running G3 over it would be meaningless.
    if abstain:
        if answer.strip() != CANONICAL_ABSTAIN:
            return Verdict(REPAIRED, ["G4:noncanonical_abstain_text"], CANONICAL_ABSTAIN, [], True)
        return Verdict(PASS, [], CANONICAL_ABSTAIN, [], True)

    # -- G4b: weak retrieval forces abstention regardless of what was said ---
    if top_similarity is not None and top_similarity < sim_floor:
        return _abstained([f"G4:top_similarity_below_floor:{top_similarity:.3f}<{sim_floor}"])

    # -- G2: citations must exist in the retrieved set ----------------------
    allowed = set(retrieved)
    unknown = [c for c in cites if c not in allowed]
    if unknown:
        kept = [c for c in cites if c in allowed]
        if not kept:
            return Verdict(BLOCKED, [f"G2:all_citations_invalid:{','.join(unknown[:3])}"],
                           answer, [], False)
        # Some valid citations remain: drop the invented ones and continue,
        # because the answer may still be fully grounded in what is left.
        reasons.append(f"G2:dropped_invalid_citations:{','.join(unknown[:3])}")
        cites = kept
    if not cites:
        return Verdict(BLOCKED, ["G2:no_citations"], answer, [], False)

    cited_text = " ".join(chunk_text.get(c, "") for c in cites)

    # -- G3: numeric grounding ---------------------------------------------
    corpus_values = {_sigfig(v) for v in extract_numbers(cited_text)}
    ungrounded = [v for v in extract_numbers(answer) if not _grounded(v, corpus_values)]
    if ungrounded:
        shown = ", ".join(f"{v:g}" for v in ungrounded[:3])
        return Verdict(BLOCKED, [f"G3:ungrounded_numbers:{shown}"], answer, cites, False)

    # -- G5: topical overlap ------------------------------------------------
    aw = content_words(answer)
    if aw:
        overlap = len(aw & content_words(cited_text)) / len(aw)
        if overlap < overlap_min:
            return _abstained([f"G5:overlap_below_threshold:{overlap:.3f}<{overlap_min}"])

    return Verdict(REPAIRED if reasons else PASS, reasons, answer, cites, False)


__all__ = [
    "enforce", "Verdict", "extract_numbers", "content_words",
    "CANONICAL_ABSTAIN", "PASS", "REPAIRED", "BLOCKED",
    "SIGFIGS", "SIM_FLOOR", "OVERLAP_MIN",
]
