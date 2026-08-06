"""R7 inspection: seeded 40-chunk sample with garbling heuristics.

Prints each sampled chunk with structural red-flag heuristics (ragged table
rows, empty-cell share, non-ascii noise, mid-word truncation) and writes the
full texts to eval-side review material. The verdicts themselves are recorded
by hand in data/INGEST_NOTES.md; if > 10% of the sample is garbled, the plan's
fallback (re-ingest from EDGAR HTML) fires and the decision is documented.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "chunks.jsonl"
OUT = ROOT / "data" / "inspection_sample.txt"

N = 40


def table_flags(text: str) -> list[str]:
    flags = []
    rows = [l for l in text.splitlines() if l.strip().startswith("|")]
    if not rows:
        return flags
    counts = {l.count("|") for l in rows if not re.match(r"^\|[-\s|]+\|$", l)}
    if len(counts) > 1:
        flags.append(f"ragged-rows(widths={sorted(counts)})")
    cells = [c.strip() for l in rows for c in l.strip("|").split("|")]
    if cells:
        empty = sum(1 for c in cells if not c) / len(cells)
        if empty > 0.4:
            flags.append(f"empty-cells({empty:.0%})")
    if re.search(r"\$\s*\|\s*[\d,]+", text):
        flags.append("split-currency-cell")
    return flags


def prose_flags(text: str) -> list[str]:
    flags = []
    if re.search(r"[a-z]-\n[a-z]", text):
        flags.append("hyphen-linebreak")
    weird = sum(1 for ch in text if ord(ch) > 0xFFFF)
    if weird > 5:
        flags.append(f"exotic-chars({weird})")
    if re.search(r"\b[a-zA-Z]{35,}\b", text):
        flags.append("run-on-token")
    return flags


def main() -> None:
    chunks = [json.loads(l) for l in CHUNKS.read_text().splitlines() if l.strip()]
    rng = random.Random(17)
    tables = [c for c in chunks if c["kind"] == "table"]
    prose = [c for c in chunks if c["kind"] == "text"]
    # tables are the R7 risk, so oversample them: 24 tables + 16 prose
    sample = rng.sample(tables, min(24, len(tables))) + rng.sample(prose, min(16, len(prose)))
    lines = []
    flagged = 0
    for c in sample:
        flags = table_flags(c["text"]) if c["kind"] == "table" else prose_flags(c["text"])
        flagged += bool(flags)
        head = (f"=== {c['chunk_id']} kind={c['kind']} tokens={c['n_tokens']} "
                f"section={' / '.join(c['section_path'])!r} flags={flags or 'none'}")
        print(head)
        lines += [head, c["text"], ""]
    OUT.write_text("\n".join(lines))
    print(f"\nsampled {len(sample)} chunks ({min(24, len(tables))} tables); "
          f"{flagged} carry heuristic flags; full texts -> {OUT}")
    sys.exit(0)


if __name__ == "__main__":
    main()
