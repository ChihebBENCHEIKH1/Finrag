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

# G4's similarity floor, tuned on dev only (40 answerable vs 15 unanswerable).
# Measured top-hit cosine:
#   answerable   min 0.551, p5 0.649, median 0.724
#   unanswerable min 0.542, median 0.633, max 0.776
#
#   floor   catches unanswerable   false-abstains answerable
#   0.55          6.7%                    0.0%
#   0.65         60.0%                    5.0%
#
# 0.55 is chosen over the stronger 0.65 deliberately. The model's own
# abstention decision already yields abstention recall 1.00 (15/15) on dev, so
# a stronger floor buys nothing on the metric it targets while spending the
# entire 5% false-abstain budget — and false abstention is this system's
# binding constraint, not its abstention rate. 0.55 costs 0% and keeps a
# little redundancy in case the model's own judgement degrades.
#
# The gate is therefore NOT what produces the abstention numbers. Saying
# otherwise would be the exact overstatement this repo exists to avoid.
SIM_FLOOR = 0.55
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

# Inline citation markers. The digits in a chunk id are not a financial figure,
# and reading them as one blocked correct answers. The model emits these in
# several shapes — [ADBE-0208], (ADBE-0208), "chunk_id: ADBE-0045", or bare —
# so the id pattern is matched with optional brackets and an optional label
# rather than in one blessed format. Anchored on the TICKER-DIGITS shape, which
# no financial quantity in these filings takes.
_CITE_MARKER_RE = re.compile(
    r"(?:chunk_?id\s*[:=]\s*)?[\[\(]?\b[A-Z]{2,6}[-_]\d{2,6}\b[\]\)]?",
    re.IGNORECASE,
)

# Dates. "September 27, 2025" contributed a day-of-month 27 that no filing
# states as a standalone figure, so date-bearing answers blocked on sight.
_MONTHS = (r"january|february|march|april|may|june|july|august|september|"
           r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
_DATE_RE = re.compile(
    rf"(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s*\d{{4}}"
    rf"|\d{{1,2}}\s+(?:{_MONTHS})\.?\s*,?\s*\d{{4}}"
    rf"|\d{{4}}-\d{{2}}-\d{{2}}",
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


def strip_non_figures(text: str) -> str:
    """Remove spans whose digits are not financial quantities: inline citation
    markers and calendar dates. Both were blocking correct answers."""
    return _DATE_RE.sub(" ", _CITE_MARKER_RE.sub(" ", text or ""))


def extract_numbers(text: str) -> list[tuple[float, float]]:
    """Every numeric quantity in `text`, as (scaled_value, bare_value) pairs.

    '$1,234.5 million' -> (1.2345e9, 1234.5); '16.2%' -> (16.2, 16.2).

    Both forms are kept because 10-K tables declare their units in a column
    header — the cell reads "11,205" while the correct answer reads "$11,205
    million". Matching only the scaled value rejected exactly those answers,
    and matching only the bare value would let a genuine scale error through.
    A figure counts as grounded if EITHER form appears in the cited text.
    """
    out: list[tuple[float, float]] = []
    for m in _NUM_RE.finditer(strip_non_figures(text)):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        try:
            bare = float(raw.replace(",", ""))
        except ValueError:
            continue
        scaled = bare * _SCALE[suffix] if suffix in _SCALE else bare
        out.append((scaled, bare))
    return out


def magnitudes(text: str) -> set[float]:
    """Every value a figure in `text` could legitimately denote, at 3 s.f."""
    vals: set[float] = set()
    for scaled, bare in extract_numbers(text):
        vals.add(_sigfig(scaled))
        vals.add(_sigfig(bare))
    return vals


def _grounded(scaled: float, bare: float, corpus_values: set[float]) -> bool:
    """Grounded if either reading of the figure appears in the cited text."""
    return _sigfig(scaled) in corpus_values or _sigfig(bare) in corpus_values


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
    corpus_values = magnitudes(cited_text)
    ungrounded = [s for s, b in extract_numbers(answer)
                  if not _grounded(s, b, corpus_values)]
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
    "enforce", "Verdict", "extract_numbers", "magnitudes",
    "strip_non_figures", "content_words",
    "CANONICAL_ABSTAIN", "PASS", "REPAIRED", "BLOCKED",
    "SIGFIGS", "SIM_FLOOR", "OVERLAP_MIN",
]
