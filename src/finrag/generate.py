"""The RAG answer path: retrieve -> prompt -> strict JSON -> enforce.

Generation is `gemini-2.5-flash-lite`. The arithmetic is in the plan: a
test-pass costs ~$0.04 here versus 2.5 months of Groq free-tier days, so the
cheap model is not a compromise, it is the only option that lets the eval run
often enough to be useful.

Two design points that carry the project:

The prompt instructs the model to quote figures **as filed** and never derive
them. That is not politeness — G3 grounds every number against cited chunk text
at 3 significant figures, so a computed year-over-year delta is unfindable and
gets blocked. Telling the model up front converts what would be a steady stream
of false blocks into a rule it can actually follow.

`enforce` runs on every answer, and a blocked answer is retried exactly once
before abstaining. The retry gets the block reason appended, so the second
attempt knows what it did wrong. One retry, not a loop: an unbounded repair
cycle turns a bounded cost into an unbounded one, and the abstention is a
perfectly good outcome.
"""

from __future__ import annotations

import json
import re

from finrag import enforce as E
from finrag.baselines import BM25Baseline
from finrag.cache import cached_generate
from finrag.vertex import VertexClient

GEN_MODEL = "gemini-2.5-flash-lite"
TOP_K = 8
MAX_OUTPUT_TOKENS = 512

PROMPT_TEMPLATE = """\
You answer questions about SEC 10-K filings using ONLY the excerpts provided.

Rules:
1. Use only the excerpts below. If they do not contain the answer, abstain.
2. Quote every figure EXACTLY as it appears in an excerpt. Never compute,
   derive, convert or round a figure — no year-over-year deltas, no ratios,
   no per-share arithmetic. If a question asks for a derived number and the
   excerpts do not state it directly, abstain.
3. Cite the chunk_id of every excerpt you used.
4. Answer in at most two sentences.

Return ONLY a JSON object with exactly these keys:
  "answer":     string — your answer, or the exact abstention string below
  "citations":  array of chunk_id strings you used (empty if abstaining)
  "abstain":    boolean
  "confidence": number between 0 and 1

The exact abstention string is:
{abstain_str}

Excerpts:
{excerpts}

Question: {question}
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_payload(text: str) -> dict | None:
    """Best-effort JSON extraction. Returns None when nothing parses, which
    G1 then blocks — a malformed response must not be silently repaired."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_RE.search(text or "")
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def format_excerpts(chunk_ids: list[str], chunk_text: dict[str, str]) -> str:
    return "\n\n".join(
        f"[{cid}]\n{chunk_text.get(cid, '')}" for cid in chunk_ids
    )


class RagSystem:
    """BM25 retrieval + flash-lite generation + the deterministic guardrails.

    BM25 rather than dense or hybrid because M2 measured all three and the
    baseline won (dev recall@5 0.875 vs 0.550 dense, 0.825 hybrid). The dense
    encoder is still loaded, but only as G4's abstention signal: cosine to the
    top hit is a calibrated relevance strength in a way BM25 scores are not.
    """

    name = "rag"

    def __init__(self, chunks: list[dict], *, k: int = TOP_K,
                 enforce_on: bool = True, use_similarity_gate: bool = True):
        self.chunks = chunks
        self.k = k
        self.enforce_on = enforce_on
        self.use_similarity_gate = use_similarity_gate
        self.text = {c["chunk_id"]: c["text"] for c in chunks}
        self.retriever = BM25Baseline(chunks)
        self.client = VertexClient(GEN_MODEL)
        self._dense = None  # lazy: only built when the similarity gate is on

    def _top_similarity(self, question: str, top_id: str) -> float | None:
        if not self.use_similarity_gate:
            return None
        if self._dense is None:
            from finrag.retrieval import DenseRetriever

            self._dense = DenseRetriever(self.chunks)
        d = self._dense
        q = d._emb.encode([question], is_query=True)[0]
        row = d.ids.index(top_id)
        return float(d.matrix[row] @ q)

    def _call(self, prompt: str) -> tuple[dict | None, dict]:
        params = {"temperature": 0.0, "max_output_tokens": MAX_OUTPUT_TOKENS,
                  "response_json": True, "thinking_budget": 0, "seed": 17}
        text, usage, _hit = cached_generate(
            GEN_MODEL, prompt, params,
            lambda: self.client.generate(
                prompt, temperature=0.0, max_output_tokens=MAX_OUTPUT_TOKENS,
                response_json=True, thinking_budget=0, purpose="generation",
            ),
        )
        return parse_payload(text), usage

    def retrieve(self, question: str, k: int) -> list[str]:
        return self.retriever.retrieve(question, k)

    def answer(self, question: str, k: int | None = None) -> dict:
        k = k or self.k
        retrieved = self.retriever.retrieve(question, k)
        prompt = PROMPT_TEMPLATE.format(
            abstain_str=E.CANONICAL_ABSTAIN,
            excerpts=format_excerpts(retrieved, self.text),
            question=question,
        )
        payload, _ = self._call(prompt)

        if not self.enforce_on:
            # A0/A4 ablation arm: report exactly what the model said.
            p = payload or {}
            return {
                "answer": p.get("answer", ""),
                "citations": p.get("citations", []) if isinstance(p.get("citations"), list) else [],
                "abstain": bool(p.get("abstain", False)),
                "verdict": "not_enforced", "reasons": [], "retried": False,
                "retrieved": retrieved,
            }

        sim = self._top_similarity(question, retrieved[0]) if retrieved else None
        v = E.enforce(payload or {}, retrieved, self.text, top_similarity=sim)

        retried = False
        if v.verdict == E.BLOCKED:
            # One retry, told why it failed. Then abstain — an unbounded repair
            # loop converts a bounded cost into an unbounded one.
            retried = True
            retry_prompt = (
                prompt
                + "\n\nYour previous answer was rejected by an automated "
                  "grounding check for this reason:\n"
                + "; ".join(v.reasons)
                + "\nEvery figure must appear verbatim in a cited excerpt. "
                  "If you cannot satisfy that, abstain."
            )
            payload2, _ = self._call(retry_prompt)
            v = E.enforce(payload2 or {}, retrieved, self.text, top_similarity=sim)
            if v.verdict == E.BLOCKED:
                v = E.Verdict(E.REPAIRED, v.reasons + ["retry_blocked:abstained"],
                              E.CANONICAL_ABSTAIN, [], True)

        out = v.as_dict()
        out["retried"] = retried
        out["retrieved"] = retrieved
        return out


class RagNoEnforce(RagSystem):
    """A4 ablation: identical pipeline with the guardrails switched off."""

    name = "rag_noenforce"

    def __init__(self, chunks: list[dict], **kw):
        super().__init__(chunks, enforce_on=False, use_similarity_gate=False, **kw)


_REGISTRY = {"rag": RagSystem, "rag_noenforce": RagNoEnforce}


def get(name: str, chunks: list[dict]):
    if name not in _REGISTRY:
        raise KeyError(f"unknown system '{name}'; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](chunks)


def known() -> list[str]:
    return sorted(_REGISTRY)
