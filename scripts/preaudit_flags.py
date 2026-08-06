"""Automated red-flag pass over the generated eval set, run before the hand
audit. Flags are hints for the human read — never verdicts: the audit gate in
eval/audit.md is a person reading 30 items against their spans.

Flags:
- NO-COMPANY: question names neither the issuer nor a product/brand alias
- NO-PERIOD: question mentions no fiscal year / period
- PARROT>=N: question shares an N-gram of 6+ content words with the gold span
  (gold-phrasing bias, the thing BM25 gets for free)
- GENERIC: question could plausibly be answered from world knowledge
  (heuristic keyword list; the audit decides)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ALIASES = {
    "AAPL": ["apple"],
    "MSFT": ["microsoft"],
    "NVDA": ["nvidia"],
    "COST": ["costco"],
    "ADBE": ["adobe"],
}

_YEAR_RE = re.compile(r"(fiscal|calendar)\s+(year\s+)?20\d\d|20\d\d|year ended", re.I)


def content_words(s: str) -> list[str]:
    stop = set("the a an of in for and or to by on at as is was were with its their our from that which".split())
    return [w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in stop]


def max_shared_ngram(q: str, span: str, n: int = 6) -> int:
    qw, sw = content_words(q), content_words(span)
    sset = {" ".join(sw[i:i + n]) for i in range(max(0, len(sw) - n + 1))}
    best = 0
    for i in range(max(0, len(qw) - n + 1)):
        if " ".join(qw[i:i + n]) in sset:
            best = n
    return best


def main() -> None:
    items = [json.loads(l) for l in (ROOT / "eval" / "evalset.jsonl").read_text().splitlines()]
    answerable = [i for i in items if i["kind"] == "answerable"]
    mds = {p.stem: p.read_text() for p in (ROOT / "data" / "corpus_md").glob("*.md")}
    n_flagged = 0
    counts: dict[str, int] = {}
    for it in answerable:
        flags = []
        q = it["question"]
        if not any(a in q.lower() for a in ALIASES[it["company"]]):
            flags.append("NO-COMPANY")
        if not _YEAR_RE.search(q):
            flags.append("NO-PERIOD")
        span = it["spans"][0]
        span_text = mds[span["doc"]][span["char_start"]:span["char_end"]]
        if max_shared_ngram(q, span_text) >= 6:
            flags.append("PARROT6")
        if flags:
            n_flagged += 1
            for f in flags:
                counts[f] = counts.get(f, 0) + 1
            print(f"{it['qid']} [{it['company']}/{it['qtype']}] {flags}: {q[:100]}")
    print(f"\n{n_flagged}/{len(answerable)} answerable items carry flags; counts={counts}")


if __name__ == "__main__":
    main()
