"""Judge harness: prompt build, verdict parsing, canary abort. No network."""

import json

import pytest

import finrag.cache as cache_mod
from finrag.eval.judge import Judge, build_prompt


class FakeClient:
    """Stands in for VertexClient; returns queued verdict JSONs."""

    model = "gemini-2.5-flash"

    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.calls = 0

    def generate(self, prompt, **kwargs):
        self.calls += 1
        v = self.verdicts.pop(0)
        return json.dumps(v), {"tok_in": 100, "tok_out": 20, "model_version": "fake"}


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_mod, "CACHE_DIR", tmp_path)


def test_build_prompt_fills_all_placeholders():
    p = build_prompt("Q?", "42", "the answer is 42", "It is 42.")
    for token in ("{question}", "{gold_answer}", "{gold_quote}", "{candidate_answer}"):
        assert token not in p
    assert "Q?" in p and "the answer is 42" in p
    # literal JSON braces of the output-shape spec must survive
    assert '{"correct": true, "quote": "...", "reason": "..."}' in p


def test_empty_candidate_is_marked():
    p = build_prompt("Q?", "42", "quote", "   ")
    assert "(empty)" in p


def test_judge_one_parses_and_caches():
    fake = FakeClient([{"correct": True, "quote": "42", "reason": "matches"}])
    judge = Judge(client=fake)
    v1 = judge.judge_one("Q?", "42", "quote", "It is 42.")
    v2 = judge.judge_one("Q?", "42", "quote", "It is 42.")  # cache hit
    assert v1["correct"] is True and v2["correct"] is True
    assert fake.calls == 1
    assert judge.cache_hits == 1
    assert judge.fresh_tok_in == 100  # only the fresh call counts as new spend


def test_malformed_verdict_raises():
    fake = FakeClient([{"quote": "x"}])  # missing 'correct'
    with pytest.raises(ValueError, match="correct"):
        Judge(client=fake).judge_one("Q?", "42", "q", "a")


def test_canaries_abort_on_lenient_judge():
    # first canary judged "correct" although its answer is known-wrong -> abort
    fake = FakeClient([{"correct": True, "quote": "", "reason": "looks fine"}])
    with pytest.raises(RuntimeError, match="CANARY"):
        Judge(client=fake).run_canaries()


def test_canaries_pass_with_strict_judge():
    fake = FakeClient(
        [
            {"correct": False, "quote": "", "reason": "wrong number"},
            {"correct": False, "quote": "", "reason": "nonsense"},
        ]
    )
    results = Judge(client=fake).run_canaries()
    assert [r["verdict"] for r in results] == [False, False]
