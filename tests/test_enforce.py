"""Golden cases for the guardrail engine.

Two things are being pinned here. First, that each gate fires on what it is
meant to catch. Second — and this is the part that usually goes untested — that
each gate does NOT fire on the legitimate cases next door to it. G3 in
particular is strict enough to be dangerous, so the false-block section carries
its own cases: rounding, scale words, comma formats, and percent phrasing all
have to survive, or the guardrail buys grounding by silently destroying correct
answers.
"""

from __future__ import annotations

import pytest

from finrag import enforce as E
from finrag.enforce import BLOCKED, CANONICAL_ABSTAIN, PASS, REPAIRED, enforce

CHUNKS = {
    "c1": "Total net sales were $391,035 million in fiscal 2024, an increase of 2%.",
    "c2": "The effective tax rate was 16.2% for fiscal 2024 compared with 16.2% in 2023.",
    "c3": "Remaining performance obligations totaled $17.6 billion as of June 30, 2025.",
    "c4": "Research and development expense was $31,370 million.",
}
RETRIEVED = ["c1", "c2", "c3", "c4"]


def run(payload, retrieved=RETRIEVED, **kw):
    return enforce(payload, retrieved, CHUNKS, **kw)


def ok(answer, citations, **kw):
    return run({"answer": answer, "citations": citations, "abstain": False}, **kw)


# ---------------------------------------------------------------- G1 schema --

def test_g1_rejects_non_dict():
    assert run(["nope"]).verdict == BLOCKED


@pytest.mark.parametrize("missing", ["answer", "citations", "abstain"])
def test_g1_rejects_missing_required_key(missing):
    p = {"answer": "x", "citations": ["c1"], "abstain": False}
    del p[missing]
    v = run(p)
    assert v.verdict == BLOCKED and "G1:missing_keys" in v.reasons[0]


def test_g1_rejects_non_string_answer():
    assert run({"answer": 42, "citations": ["c1"], "abstain": False}).verdict == BLOCKED


def test_g1_rejects_non_bool_abstain():
    assert run({"answer": "x", "citations": ["c1"], "abstain": "yes"}).verdict == BLOCKED


def test_g1_rejects_citations_not_list_of_str():
    assert run({"answer": "x", "citations": [1, 2], "abstain": False}).verdict == BLOCKED


def test_g1_ignores_extra_keys():
    v = ok("The effective tax rate was 16.2%.", ["c2"])
    assert v.ok
    v2 = run({"answer": "The effective tax rate was 16.2%.", "citations": ["c2"],
              "abstain": False, "confidence": 0.99, "extra": None})
    assert v2.verdict == PASS


def test_confidence_is_never_acted_on():
    """A high self-reported confidence must not rescue an ungrounded number."""
    v = run({"answer": "Net sales were $999,999 million.", "citations": ["c1"],
             "abstain": False, "confidence": 1.0})
    assert v.verdict == BLOCKED and v.reasons[0].startswith("G3:")


# ------------------------------------------------------------- G2 citations --

def test_g2_blocks_when_every_citation_is_invented():
    v = ok("Net sales were $391,035 million.", ["c99"])
    assert v.verdict == BLOCKED and "G2:all_citations_invalid" in v.reasons[0]


def test_g2_blocks_empty_citation_list():
    v = ok("Net sales were $391,035 million.", [])
    assert v.verdict == BLOCKED and "G2:no_citations" in v.reasons[0]


def test_g2_drops_invented_citation_but_keeps_a_valid_one():
    v = ok("Net sales were $391,035 million.", ["c1", "c99"])
    assert v.verdict == REPAIRED
    assert v.citations == ["c1"]
    assert any(r.startswith("G2:dropped_invalid_citations") for r in v.reasons)


def test_g2_citation_outside_retrieved_set_is_invalid_even_if_it_exists():
    # c4 is a real chunk but was not retrieved for this question.
    v = ok("R&D expense was $31,370 million.", ["c4"], )
    assert v.ok
    v2 = enforce({"answer": "R&D expense was $31,370 million.", "citations": ["c4"],
                  "abstain": False}, ["c1", "c2"], CHUNKS)
    assert v2.verdict == BLOCKED


# --------------------------------------------------------------- G3 numbers --

def test_g3_blocks_a_fabricated_figure():
    v = ok("Total net sales were $412,000 million.", ["c1"])
    assert v.verdict == BLOCKED and v.reasons[0].startswith("G3:ungrounded_numbers")


def test_g3_blocks_a_derived_year_over_year_figure():
    """Derived arithmetic is blocked by design — it is not in any chunk."""
    v = ok("Net sales grew by $7,821 million year over year.", ["c1"])
    assert v.verdict == BLOCKED


def test_g3_blocks_when_the_number_belongs_to_an_uncited_chunk():
    v = ok("The effective tax rate was 16.2%.", ["c1"])
    assert v.verdict == BLOCKED


def test_g3_reports_the_offending_values():
    """Reasons name the normalised magnitudes, since those are what was compared."""
    v = ok("Sales were $412,000 million and margin was 77%.", ["c1"])
    assert v.verdict == BLOCKED
    assert "4.12e+11" in v.reasons[0] and "77" in v.reasons[0]


# ------------------------------------- G3 false-block cases (>= 6 required) --

def test_g3_allows_exact_match_with_commas():
    assert ok("Total net sales were $391,035 million.", ["c1"]).ok


def test_g3_allows_the_same_value_written_without_commas():
    assert ok("Total net sales were $391035 million.", ["c1"]).ok


def test_g3_allows_legitimate_rounding_to_three_sigfigs():
    # 391,035 million -> 3.91e11; "391 billion" -> 3.91e11 at 3 s.f.
    assert ok("Total net sales were $391 billion.", ["c1"]).ok


def test_g3_allows_a_scale_word_restatement():
    assert ok("Remaining performance obligations were $17,600 million.", ["c3"]).ok


def test_g3_allows_percent_written_as_the_word():
    assert ok("The effective tax rate was 16.2 percent.", ["c2"]).ok


def test_g3_allows_a_number_repeated_from_a_second_cited_chunk():
    assert ok("Net sales were $391,035 million and the tax rate was 16.2%.",
              ["c1", "c2"]).ok


def test_g3_allows_an_answer_with_no_numbers_at_all():
    assert ok("Net sales increased relative to the prior fiscal year.", ["c1"]).ok


def test_g3_sigfig_rounding_is_symmetric():
    assert E._sigfig(391035e6) == E._sigfig(391e9)
    assert E._sigfig(16.234) == E._sigfig(16.2)
    assert E._sigfig(0) == 0.0


def test_extract_numbers_returns_scaled_and_bare_readings():
    assert E.extract_numbers("$1,234.5 million") == [(1.2345e9, 1234.5)]
    assert E.extract_numbers("17.6 billion") == [(1.76e10, 17.6)]
    assert E.extract_numbers("16.2%") == [(16.2, 16.2)]
    assert E.extract_numbers("no figures here") == []


# -------- regressions from the dev run: G3 blocked 13/40 correct answers -----

def test_g3_ignores_inline_citation_markers():
    """'[ADBE-0208]' is a chunk id, not a $208 figure."""
    assert E.extract_numbers("Revenue rose. [ADBE-0208]") == []
    assert ok("Net sales were $391,035 million. [AAPL-0038]", ["c1"]).ok


def test_g3_ignores_dates():
    """'September 27, 2025' must not contribute a figure of 27."""
    assert E.extract_numbers("as of September 27, 2025") == []
    assert E.extract_numbers("on 2025-09-27") == []
    assert ok("As of September 27, 2025 the tax rate was 16.2%.", ["c2"]).ok


def test_g3_accepts_a_scaled_figure_against_a_table_cell_in_millions():
    """10-K tables declare units in the header: the cell says '11,205' while
    the correct answer says '$11,205 million'. Both must count as grounded."""
    chunks = {"t1": "(in millions) Operating lease right-of-use assets 11,205"}
    v = enforce({"answer": "Operating lease right-of-use assets were $11,205 million.",
                 "citations": ["t1"], "abstain": False}, ["t1"], chunks)
    assert v.ok, v.reasons


def test_g3_still_blocks_a_genuinely_absent_figure_despite_the_two_readings():
    chunks = {"t1": "(in millions) Operating lease right-of-use assets 11,205"}
    v = enforce({"answer": "Operating lease assets were $99,999 million.",
                 "citations": ["t1"], "abstain": False}, ["t1"], chunks)
    assert v.verdict == BLOCKED


def test_strip_non_figures_leaves_real_figures_alone():
    out = E.strip_non_figures("On May 5, 2025 sales were $391,035 million [AAPL-0001]")
    assert "391,035" in out and "2025" not in out and "AAPL" not in out


# ------------------------------------------------------------ G4 abstention --

def test_g4_canonical_abstention_passes_untouched():
    v = run({"answer": CANONICAL_ABSTAIN, "citations": [], "abstain": True})
    assert v.verdict == PASS and v.abstain and v.answer == CANONICAL_ABSTAIN


def test_g4_rewrites_a_noncanonical_abstention():
    v = run({"answer": "Sorry, I don't know.", "citations": [], "abstain": True})
    assert v.verdict == REPAIRED and v.answer == CANONICAL_ABSTAIN and v.abstain


def test_g4_abstention_is_not_subjected_to_numeric_grounding():
    v = run({"answer": CANONICAL_ABSTAIN, "citations": [], "abstain": True})
    assert not any(r.startswith("G3") for r in v.reasons)


def test_g4_low_similarity_forces_abstention_over_a_confident_answer():
    v = ok("Total net sales were $391,035 million.", ["c1"], top_similarity=0.10)
    assert v.abstain and v.answer == CANONICAL_ABSTAIN
    assert v.reasons[0].startswith("G4:top_similarity_below_floor")


def test_g4_similarity_at_the_floor_is_allowed():
    assert ok("Total net sales were $391,035 million.", ["c1"],
              top_similarity=E.SIM_FLOOR).ok


def test_g4_missing_similarity_does_not_force_abstention():
    assert ok("Total net sales were $391,035 million.", ["c1"],
              top_similarity=None).ok


# --------------------------------------------------------------- G5 overlap --

def test_g5_downgrades_an_off_topic_answer():
    v = ok("Penguins migrate across Antarctic pack ice during winter months.",
           ["c1"])
    assert v.abstain and v.reasons[0].startswith("G5:overlap_below_threshold")


def test_g5_keeps_an_on_topic_answer():
    assert ok("Total net sales were $391,035 million in fiscal 2024.", ["c1"]).verdict == PASS


def test_g5_ignores_stopwords_when_measuring_overlap():
    # Nearly all stopwords: the few content words present are all in the chunk.
    assert ok("The net sales of the fiscal year.", ["c1"]).ok


def test_content_words_drops_stopwords_and_short_tokens():
    # "the", "of", "a" are stopwords; "we" is under the 3-char floor.
    assert E.content_words("The net sales of a fiscal year we") == {
        "net", "sales", "fiscal", "year"
    }


# ------------------------------------------------------------------ ordering --

def test_gate_order_schema_before_citations():
    v = run({"answer": "x", "abstain": False})  # no citations key at all
    assert v.reasons[0].startswith("G1:")


def test_gate_order_abstention_before_numeric_grounding():
    v = run({"answer": "Net sales were $999,999 million.", "citations": [],
             "abstain": True})
    assert v.abstain and not any(r.startswith("G3") for r in v.reasons)


def test_verdict_serialises_for_the_report():
    d = ok("Total net sales were $391,035 million.", ["c1"]).as_dict()
    assert set(d) == {"verdict", "reasons", "answer", "citations", "abstain"}


@pytest.mark.parametrize("marker", [
    "[ADBE-0208]", "(ADBE-0208)", "chunk_id: ADBE-0045", "ADBE-0045",
])
def test_g3_ignores_every_citation_marker_shape(marker):
    """The model emits chunk ids in several shapes; none is a financial figure."""
    assert E.extract_numbers(f"Revenue rose. {marker}") == []


def test_citation_stripping_does_not_eat_a_real_figure_next_to_a_marker():
    assert E.extract_numbers("Revenue was $391,035 million [AAPL-0038]") == [
        (391035000000.0, 391035.0)
    ]
