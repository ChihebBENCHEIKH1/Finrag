"""LLM judge (tier 2): gemini-2.5-flash, temp 0, versioned prompt, canaries.

Every judged run starts with two canary items whose candidate answers are
known-wrong; if the judge marks either correct the run aborts — a judge that
cannot fail an obviously wrong answer produces no numbers. All calls go
through the committed prompt-hash cache, so replays are offline and $0.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from finrag.cache import cached_generate
from finrag.vertex import VertexClient

ROOT = Path(__file__).resolve().parents[2].parent
JUDGE_PROMPT_PATH = ROOT / "eval" / "judge_v1.md"
CANARIES_PATH = ROOT / "eval" / "canaries.json"

JUDGE_MODEL = "gemini-2.5-flash"
_GEN_PARAMS = {
    "temperature": 0.0,
    "max_output_tokens": 512,
    "response_json": True,
    "thinking_budget": 0,
}


def judge_prompt_sha(path: Path = JUDGE_PROMPT_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_prompt(question: str, gold_answer: str, gold_quote: str, candidate: str) -> str:
    tpl = JUDGE_PROMPT_PATH.read_text()
    for token, value in [
        ("{question}", question),
        ("{gold_answer}", gold_answer),
        ("{gold_quote}", gold_quote),
        ("{candidate_answer}", candidate if candidate.strip() else "(empty)"),
    ]:
        tpl = tpl.replace(token, value)
    return tpl


def _parse_verdict(text: str) -> dict:
    v = json.loads(text)
    if not isinstance(v.get("correct"), bool):
        raise ValueError(f"judge verdict missing boolean 'correct': {text[:200]}")
    return v


class Judge:
    def __init__(self, client: VertexClient | None = None, purpose: str = "judge"):
        self.client = client or VertexClient(JUDGE_MODEL)
        self.purpose = purpose
        self.calls = 0
        self.cache_hits = 0
        self.tok_in = 0
        self.tok_out = 0
        self.fresh_tok_in = 0
        self.fresh_tok_out = 0

    def judge_one(self, question: str, gold_answer: str, gold_quote: str, candidate: str) -> dict:
        prompt = build_prompt(question, gold_answer, gold_quote, candidate)
        params = {**_GEN_PARAMS, "model": self.client.model, "judge_prompt_sha": judge_prompt_sha()}

        def call() -> tuple[str, dict]:
            return self.client.generate(
                prompt,
                temperature=_GEN_PARAMS["temperature"],
                max_output_tokens=_GEN_PARAMS["max_output_tokens"],
                response_json=True,
                thinking_budget=_GEN_PARAMS["thinking_budget"],
                purpose=self.purpose,
            )

        text, usage, hit = cached_generate(self.client.model, prompt, params, call)
        self.calls += 1
        self.cache_hits += hit
        self.tok_in += usage.get("tok_in", 0)
        self.tok_out += usage.get("tok_out", 0)
        if not hit:
            self.fresh_tok_in += usage.get("tok_in", 0)
            self.fresh_tok_out += usage.get("tok_out", 0)
        return _parse_verdict(text)

    def run_canaries(self) -> list[dict]:
        """Judge the known-wrong canaries; abort the run on any 'correct'."""
        canaries = json.loads(CANARIES_PATH.read_text())
        results = []
        for c in canaries:
            v = self.judge_one(c["question"], c["gold_answer"], c["gold_quote"], c["candidate_answer"])
            results.append({"id": c["id"], "verdict": v["correct"]})
            if v["correct"] is not c["expected_verdict"]:
                raise RuntimeError(
                    f"CANARY FAILURE: judge marked {c['id']} as correct; aborting the run "
                    "(a judge that passes a known-wrong answer produces no usable numbers)"
                )
        return results
