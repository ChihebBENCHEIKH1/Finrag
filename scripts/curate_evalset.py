"""Hand-curation pass over the generated eval set (protocol R3 direction).

After the one pre-registered regeneration, audit #2 still measured >10%
defects, all in three identifiable classes. This script applies the audit's
findings CORPUS-WIDE (never just to the audited sample — cleaning only
sampled items would bias the measured rate):

1. drop open-list questions ("one of", "some of", …) — gold is non-unique;
2. drop items whose gold quote is standard accounting boilerplate,
   answerable without the filing;
3. drop items on a hand-reviewed wrong-gold list (populated by reading every
   table item's gold cell against its chunk — see eval/audit.md).

Survivors are re-split (same seeded stratification) and re-numbered.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.eval.make_evalset import (  # noqa: E402
    DEV_ANSWERABLE,
    DEV_UNANSWERABLE,
    EVALSET_PATH,
    stratified_split,
)

OPEN_LIST_RE = re.compile(
    r"\b(one of|some of|an example|one factor|one risk|one reason|one type|"
    r"a potential|one potential|examples of)\b", re.I
)
BOILERPLATE_RE = re.compile(
    r"(basis for making judgments about the carrying values"
    r"|transfer of control of promised products or services"
    r"|reduction in revenue and accrue"
    r"|responsibility\s+of\s+the\s+Company's\s+management)", re.I
)

# populated from the hand arithmetic check of all table items (eval/audit.md)
WRONG_GOLD_QIDS: set[str] = set(
    json.loads((Path(__file__).parent / "wrong_gold_qids.json").read_text())
    if (Path(__file__).parent / "wrong_gold_qids.json").exists()
    else []
)


def main() -> None:
    items = [json.loads(l) for l in EVALSET_PATH.read_text().splitlines() if l.strip()]
    answerable = [i for i in items if i["kind"] == "answerable"]
    unanswerable = [i for i in items if i["kind"] == "unanswerable"]

    kept, dropped = [], []
    for it in answerable:
        if it["qid"] in WRONG_GOLD_QIDS:
            dropped.append((it["qid"], "wrong-gold (hand check)", it["question"][:70]))
        elif OPEN_LIST_RE.search(it["question"]):
            dropped.append((it["qid"], "open-list question", it["question"][:70]))
        elif BOILERPLATE_RE.search(it.get("gold_quote", "") + " " + (it.get("gold_quote2") or "")):
            dropped.append((it["qid"], "boilerplate gold", it["question"][:70]))
        else:
            kept.append(it)

    for qid, reason, q in dropped:
        print(f"DROP {qid}: {reason} :: {q}")
    print(f"\nkept {len(kept)}/{len(answerable)} answerable; dropped {len(dropped)}")

    stratified_split(kept, DEV_ANSWERABLE, lambda it: (it["company"], it["qtype"]))
    stratified_split(unanswerable, DEV_UNANSWERABLE, lambda it: it["qtype"])
    kept.sort(key=lambda it: (it["company"], it["qtype"], it["spans"][0]["char_start"]))
    for i, it in enumerate(kept, 1):
        it["qid"] = f"a-{i:04d}"
    for i, it in enumerate(unanswerable, 1):
        it["qid"] = f"u-{i:04d}"
    with EVALSET_PATH.open("w") as f:
        for it in kept + unanswerable:
            ordered = {"qid": it["qid"], "split": it["split"],
                       **{k: v for k, v in it.items() if k not in {"qid", "split"}}}
            f.write(json.dumps(ordered, ensure_ascii=False) + "\n")
    from collections import Counter

    print("split x kind:", Counter((i["split"], i["kind"]) for i in kept + unanswerable))
    print(f"wrote {EVALSET_PATH} ({len(kept) + len(unanswerable)} items)")


if __name__ == "__main__":
    main()
