"""Eval-set construction (M1): span-first synthetic questions + hand-written
unanswerables + seeded stratified split.

Span-first means the evidence is chosen BEFORE the model writes anything: a
seeded sample of chunks provides the excerpts, the model must return a
verbatim quote from its excerpt, and the quote is located in the canonical
markdown to become the gold char-offset span. Items whose quote does not
reproduce exactly at the recorded offsets are rejected — gold offsets are
validated by construction, the model is only trusted for wording.

Costs are estimated BEFORE any call and the run aborts above --max-cost.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import yaml

from finrag.cache import cached_generate
from finrag.vertex import VertexClient, cost_usd, total_spend

ROOT = Path(__file__).resolve().parents[2].parent
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
MD_DIR = ROOT / "data" / "corpus_md"
CORPUS_YAML = ROOT / "configs" / "corpus.yaml"
UNANSWERABLE_PATH = ROOT / "eval" / "unanswerable.jsonl"
EVALSET_PATH = ROOT / "eval" / "evalset.jsonl"
AUDIT_SAMPLE_PATH = ROOT / "eval" / "audit_sample.md"

GEN_MODEL = "gemini-2.5-flash"
MIX = {"factual": 12, "table": 8, "multi": 4}  # per company -> 24 x 5 = 120
DEV_ANSWERABLE, DEV_UNANSWERABLE = 40, 15
AUDIT_N = 30

_BANNED_RE = re.compile(
    r"\b(excerpt|passage|document|the table above|this table|this filing|provided text"
    r"|form 10-k|10-k filing|this report|md&a|management's discussion)\b",
    re.I,
)
_SKIP_SECTION_RE = re.compile(r"signature|exhibit|table of contents|index", re.I)

PROMPT = """You write evaluation questions for a question-answering system over SEC 10-K filings.

Below is an excerpt from {company}'s Form 10-K for the fiscal year ended {period}.

Write ONE question that:
- is answerable SOLELY from the excerpt, with a single unambiguous answer;
- has exactly ONE defensible answer in the excerpt: never ask for "one factor",
  "an example", or anything drawn from a list of alternatives — if the excerpt
  lists several factors, ask for the full list or for a uniquely identified item;
- names the company and the fiscal year or period, so it stands entirely alone;
- cannot be answered from general knowledge without this filing: no standard
  accounting-policy boilerplate (e.g., how revenue is recognized, how rebates
  are treated under GAAP), no brand trivia (e.g., who owns a trademark), no
  facts a well-read investor already knows;
- never asks what a report, section, or exhibit covers or contains
  (no "Form 10-K", "MD&A", "Item 8" style questions);
- {type_instruction}
- paraphrases rather than copying the excerpt's distinctive phrasing, and never
  refers to "the excerpt", "the document", "the table", or "the filing text".

Also produce:
- "answer": the concise gold answer (short phrase; keep units and scale, e.g. "$391,035 million");
- "quote": the minimal verbatim substring of the excerpt proving the answer — copy it
  CHARACTER-FOR-CHARACTER, including "$", "%", commas, spacing.{quote2_instruction}

Return JSON only: {{"question": "...", "answer": "...", "quote": "..."{quote2_field}}}

EXCERPT (section: {section}):
{text}
"""

TYPE_INSTRUCTIONS = {
    "factual": "asks about a fact, policy, risk, or event stated in the excerpt;",
    "table": "asks for one specific figure from the table, naming the exact row line item AND the exact column (fiscal year or category) so that exactly one cell answers — double-check which column the fiscal year maps to;",
    "multi": "requires combining information from BOTH excerpts and is NOT answerable from either excerpt alone;",
}


def load_chunks() -> list[dict]:
    return [json.loads(l) for l in CHUNKS_PATH.read_text().splitlines() if l.strip()]


def _alpha_ratio(text: str) -> float:
    letters = sum(c.isalpha() for c in text)
    return letters / max(1, len(text))


def eligible(chunks: list[dict]) -> dict[str, dict[str, list[dict]]]:
    """Per company: candidate chunks for factual / table / multi items."""
    out: dict[str, dict[str, list[dict]]] = {}
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc"], []).append(c)
    for doc, cs in by_doc.items():
        cs = sorted(cs, key=lambda c: c["seq"])
        prose = [
            c for c in cs[3:]
            if c["kind"] == "text" and 120 <= c["n_tokens"] <= 480
            and not _SKIP_SECTION_RE.search(" / ".join(c["section_path"]))
            and _alpha_ratio(c["text"]) > 0.5
        ]
        tables = [
            c for c in cs
            if c["kind"] == "table" and c["n_tokens"] <= 700
            and len(re.findall(r"\d", c["text"])) >= 12
            and not _SKIP_SECTION_RE.search(" / ".join(c["section_path"]))
        ]
        pairs = []
        for a, b in zip(prose, prose[1:]):
            if a["section_path"] == b["section_path"] and b["seq"] == a["seq"] + 1:
                pairs.append((a, b))
        out[doc] = {"factual": prose, "table": tables, "multi": pairs}
    return out


def build_prompt(company: str, period: str, qtype: str, chunks_for_item: list[dict]) -> str:
    if qtype == "multi":
        text = (
            "EXCERPT 1:\n" + chunks_for_item[0]["text"]
            + "\n\nEXCERPT 2:\n" + chunks_for_item[1]["text"]
        )
        q2i = (
            '\n- "quote2": the minimal verbatim substring of the OTHER excerpt also needed '
            "for the answer, copied character-for-character."
        )
        q2f = ', "quote2": "..."'
    else:
        text = chunks_for_item[0]["text"]
        q2i, q2f = "", ""
    return PROMPT.format(
        company=company,
        period=period,
        type_instruction=TYPE_INSTRUCTIONS[qtype],
        quote2_instruction=q2i,
        quote2_field=q2f,
        section=" / ".join(chunks_for_item[0]["section_path"]) or "(front matter)",
        text=text,
    )


def locate_quote(quote: str, chunk: dict, md_text: str) -> tuple[int, int] | None:
    """Exact-match the quote inside the chunk's own char range."""
    if not quote or len(quote) < 3:
        return None
    seg = md_text[chunk["char_start"]:chunk["char_end"]]
    idx = seg.find(quote)
    if idx < 0:
        return None
    start = chunk["char_start"] + idx
    return (start, start + len(quote))


def _digits(s: str) -> set[str]:
    return set(re.findall(r"\d[\d,.]*", s.replace(",", "")))


def validate(cand: dict, qtype: str, chunks_for_item: list[dict], mds: dict[str, str]) -> tuple[dict | None, str]:
    q, a = cand.get("question", ""), cand.get("answer", "")
    if not q or not a or len(q) > 350 or len(a) > 250:
        return None, "missing/oversized fields"
    if _BANNED_RE.search(q):
        return None, "question references the source text"
    quotes = [cand.get("quote", "")]
    if qtype == "multi":
        quotes.append(cand.get("quote2", ""))
    spans = []
    for i, quote in enumerate(quotes):
        located = None
        for c in chunks_for_item:
            located = locate_quote(quote, c, mds[c["doc"]])
            if located:
                spans.append({"doc": c["doc"], "char_start": located[0], "char_end": located[1]})
                break
        if not located:
            return None, f"quote{i or ''} not found verbatim in source"
    if _digits(a):
        allq = " ".join(quotes).replace(",", "")
        if not any(d.rstrip(".") in allq for d in _digits(a)):
            return None, "numeric answer not present in quote"
    return {"question": q.strip(), "answer": a.strip(), "quotes": quotes, "spans": spans}, "ok"


def generate_answerable(max_cost: float, dry_run: bool) -> list[dict]:
    chunks = load_chunks()
    corpus = yaml.safe_load(CORPUS_YAML.read_text())
    mds = {p.stem: p.read_text() for p in MD_DIR.glob("*.md")}
    pools = eligible(chunks)
    rng = random.Random(17)

    plan: list[tuple[str, str, list[dict]]] = []  # (company, qtype, chunks)
    for company in sorted(pools):
        period = corpus["documents"][company]["report_date"]
        for qtype, quota in MIX.items():
            pool = list(pools[company][qtype])
            rng.shuffle(pool)
            take = pool[: quota * 2 + 4]  # candidates incl. retry headroom
            for cand in take:
                cs = list(cand) if qtype == "multi" else [cand]
                plan.append((company, qtype, cs, period))

    # cost estimate BEFORE any call: chars/4 in, ~220 tokens out per item,
    # assume every quota item costs one call and 25% need a retry
    n_calls = sum(q for q in MIX.values()) * len(pools) * 1.25
    avg_prompt_chars = sum(
        len(build_prompt(c, p, t, cs)) for c, t, cs, p in plan[:40]
    ) / min(40, len(plan))
    est = n_calls * cost_usd(GEN_MODEL, int(avg_prompt_chars / 4), 220)
    print(f"estimated generation cost: ${est:.3f} for ~{int(n_calls)} calls "
          f"(avg prompt {int(avg_prompt_chars)} chars); already spent: ${total_spend():.3f}")
    if est + total_spend() > max_cost:
        print(f"ABORT: estimate exceeds --max-cost ${max_cost:.2f}", file=sys.stderr)
        sys.exit(3)
    if dry_run:
        sys.exit(0)

    client = VertexClient(GEN_MODEL)
    items: list[dict] = []
    filled: dict[tuple[str, str], int] = {}
    rejects: list[dict] = []
    for company, qtype, cs, period in plan:
        if filled.get((company, qtype), 0) >= MIX[qtype]:
            continue
        prompt = build_prompt(company, period, qtype, cs)
        params = {"model": GEN_MODEL, "temperature": 0.0, "max_output_tokens": 1024,
                  "response_json": True, "thinking_budget": 0, "purpose": "evalset"}

        def call(p=prompt):
            return client.generate(p, temperature=0.0, max_output_tokens=1024,
                                   response_json=True, thinking_budget=0, purpose="evalset")

        text, usage, hit = cached_generate(GEN_MODEL, prompt, params, call)
        try:
            cand = json.loads(text)
        except json.JSONDecodeError:
            rejects.append({"company": company, "qtype": qtype, "reason": "bad json"})
            continue
        valid, reason = validate(cand, qtype, cs, mds)
        if valid is None:
            rejects.append({"company": company, "qtype": qtype, "reason": reason,
                            "question": cand.get("question", "")[:120]})
            continue
        items.append({
            "kind": "answerable",
            "qtype": qtype,
            "company": company,
            "fiscal_period_end": period,
            "question": valid["question"],
            "gold_answer": valid["answer"],
            "gold_quote": valid["quotes"][0],
            **({"gold_quote2": valid["quotes"][1]} if qtype == "multi" else {}),
            "spans": valid["spans"],
            "source_chunks": [c["chunk_id"] for c in cs],
            "generator": GEN_MODEL,
        })
        filled[(company, qtype)] = filled.get((company, qtype), 0) + 1

    print(f"generated {len(items)} valid items; {len(rejects)} rejects")
    short = {k: MIX[k[1]] - v for k, v in filled.items() if v < MIX[k[1]]}
    if short:
        print(f"quota shortfalls: {short}")
    (ROOT / "eval" / "gen_rejects.json").write_text(json.dumps(rejects, indent=1))
    return items


def load_unanswerable() -> list[dict]:
    items = [json.loads(l) for l in UNANSWERABLE_PATH.read_text().splitlines() if l.strip()]
    for it in items:
        assert it["kind"] == "unanswerable" and it["qtype"] in {
            "wrong_company", "absent_metric", "post_period"
        }, f"bad unanswerable item: {it}"
    return items


def stratified_split(items: list[dict], dev_total: int, keyfn) -> None:
    """Assign item['split'] in place: dev_total to dev, rest to test (seeded)."""
    rng = random.Random(17)
    groups: dict[tuple, list[dict]] = {}
    for it in items:
        groups.setdefault(keyfn(it), []).append(it)
    n = len(items)
    quotas: list[tuple[tuple, int, float]] = []
    for key in sorted(groups):
        exact = len(groups[key]) * dev_total / n
        quotas.append((key, int(exact), exact - int(exact)))
    assigned = sum(q for _, q, _ in quotas)
    for key, _, _ in sorted(quotas, key=lambda t: (-t[2], t[0]))[: dev_total - assigned]:
        quotas = [(k, q + 1, f) if k == key else (k, q, f) for k, q, f in quotas]
    for key, quota, _ in quotas:
        group = sorted(groups[key], key=lambda it: it["question"])
        rng.shuffle(group)
        for i, it in enumerate(group):
            it["split"] = "dev" if i < quota else "test"


def build(max_cost: float, dry_run: bool) -> None:
    answerable = generate_answerable(max_cost, dry_run)
    unanswerable = load_unanswerable()
    stratified_split(answerable, DEV_ANSWERABLE, lambda it: (it["company"], it["qtype"]))
    stratified_split(unanswerable, DEV_UNANSWERABLE, lambda it: it["qtype"])
    answerable.sort(key=lambda it: (it["company"], it["qtype"], it["spans"][0]["char_start"]))
    for i, it in enumerate(answerable, 1):
        it["qid"] = f"a-{i:04d}"
    for i, it in enumerate(unanswerable, 1):
        it["qid"] = f"u-{i:04d}"
    allitems = answerable + unanswerable
    with EVALSET_PATH.open("w") as f:
        for it in allitems:
            ordered = {"qid": it["qid"], "split": it["split"], **{k: v for k, v in it.items()
                       if k not in {"qid", "split"}}}
            f.write(json.dumps(ordered, ensure_ascii=False) + "\n")
    from collections import Counter
    print("split x kind:", Counter((i["split"], i["kind"]) for i in allitems))
    print("qtype mix:", Counter((i["kind"], i["qtype"]) for i in allitems))
    print(f"wrote {EVALSET_PATH} ({len(allitems)} items)")


def audit_sample() -> None:
    """Seeded 30-item sample sheet for the hand audit (verdicts go in audit.md)."""
    items = [json.loads(l) for l in EVALSET_PATH.read_text().splitlines() if l.strip()]
    answerable = [i for i in items if i["kind"] == "answerable"]
    rng = random.Random(17)
    sample = sorted(rng.sample(answerable, AUDIT_N), key=lambda it: it["qid"])
    mds = {p.stem: p.read_text() for p in MD_DIR.glob("*.md")}
    lines = ["# Audit sample (seeded, n=30) — raw material for eval/audit.md\n"]
    for it in sample:
        span = it["spans"][0]
        ctx = mds[span["doc"]][max(0, span["char_start"] - 150): span["char_end"] + 150]
        lines += [
            f"## {it['qid']} [{it['company']}/{it['qtype']}/{it['split']}]",
            f"Q: {it['question']}",
            f"GOLD: {it['gold_answer']}",
            f"QUOTE: {it['gold_quote']}",
            f"CONTEXT: …{ctx}…".replace("\n", " "),
            "",
        ]
    AUDIT_SAMPLE_PATH.write_text("\n".join(lines))
    print(f"wrote {AUDIT_SAMPLE_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-cost", type=float, default=0.90)
    ap.add_argument("--dry-run", action="store_true", help="estimate cost and exit")
    ap.add_argument("--audit-sample", action="store_true")
    args = ap.parse_args()
    if args.audit_sample:
        audit_sample()
        return
    build(args.max_cost, args.dry_run)


if __name__ == "__main__":
    main()
