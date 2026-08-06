"""Check hand-written unanswerable questions against the corpus.

For each item, every verify_pattern is grepped (case-insensitive) over all
canonical markdown. A hit does NOT automatically disqualify the question —
patterns are deliberately broad (competitor names appear in risk factors) —
it surfaces the context for a human decision: is the *asked fact* present?
Hits are printed with context; the review outcome is recorded in
eval/audit.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "eval" / "unanswerable.jsonl"
MD_DIR = ROOT / "data" / "corpus_md"


def main() -> None:
    mds = {p.stem: p.read_text() for p in sorted(MD_DIR.glob("*.md"))}
    items = [json.loads(l) for l in ITEMS.read_text().splitlines() if l.strip()]
    clean = 0
    for i, it in enumerate(items, 1):
        hits = []
        for pat in it["verify_patterns"]:
            for doc, md in mds.items():
                for m in re.finditer(re.escape(pat), md, re.I):
                    s = max(0, m.start() - 60)
                    ctx = md[s:m.end() + 60].replace("\n", " ")
                    hits.append(f"{doc}: …{ctx}…")
        status = "CLEAN" if not hits else f"{len(hits)} HITS -> review"
        clean += not hits
        print(f"[{i:02d}] ({it['qtype']}) {it['question'][:80]}")
        print(f"     {status}")
        for h in hits[:4]:
            print(f"       {h[:180]}")
        if len(hits) > 4:
            print(f"       … and {len(hits) - 4} more")
    print(f"\n{clean}/{len(items)} items have zero pattern hits; the rest need human review")


if __name__ == "__main__":
    main()
