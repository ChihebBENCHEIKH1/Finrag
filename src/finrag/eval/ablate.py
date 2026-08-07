"""A4 — do the guardrails earn their keep?

Runs the identical pipeline twice, guardrails off and on, over the same items,
and reports the metric the whole project exists to produce: the
**hallucinated-number rate**, defined as the fraction of non-abstaining answers
containing at least one figure that does not appear in a cited chunk.

The measurement is deliberately two-sided. Reporting only what G3 catches would
make any strict gate look good — a gate that blocks everything has a perfect
catch rate and is useless. So this also reports what enforcement costs:
answers blocked, answers downgraded to abstention, and the false-abstain rate
on questions that were genuinely answerable.

Note the asymmetry in what the two arms are scored on. With guardrails OFF, the
hallucinated-number rate is measured over what the model actually emitted. With
them ON, it is measured over what survived — which is the number a user of the
system would experience, and the only one that means anything operationally.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finrag import enforce as E
from finrag.eval.score import (
    CHUNKS_PATH,
    EVALSET_PATH,
    get_system,
    load_jsonl,
)

ROOT = Path(__file__).resolve().parents[2].parent


def ungrounded_numbers(answer: str, citations: list[str],
                       chunk_text: dict[str, str]) -> list[float]:
    """Figures in `answer` absent from the cited chunks, at 3 significant figures.

    Independent of the guardrail's own decision: this is the audit, so it
    recomputes grounding from scratch rather than reading a verdict.
    """
    cited = " ".join(chunk_text.get(c, "") for c in citations)
    corpus = E.magnitudes(cited)
    return [s for s, b in E.extract_numbers(answer)
            if E._sigfig(s) not in corpus and E._sigfig(b) not in corpus]


def run_arm(system, answerable: list[dict], unanswerable: list[dict],
            chunk_text: dict[str, str], k: int) -> dict:
    n_hallucinated = n_answered = 0
    blocked = downgraded = retried = false_abstain = 0
    abstained_unans = 0
    examples: list[dict] = []

    for item in answerable:
        out = system.answer(item["question"], k)
        if out.get("abstain"):
            false_abstain += 1
        else:
            n_answered += 1
            bad = ungrounded_numbers(out["answer"], out.get("citations", []), chunk_text)
            if bad:
                n_hallucinated += 1
                if len(examples) < 8:
                    examples.append({"qid": item["qid"], "ungrounded": bad[:3],
                                     "answer": out["answer"][:220]})
        if out.get("verdict") == E.BLOCKED:
            blocked += 1
        if any(r.startswith(("G4:", "G5:", "retry_blocked")) for r in out.get("reasons", [])):
            downgraded += 1
        retried += bool(out.get("retried"))

    for item in unanswerable:
        out = system.answer(item["question"], k)
        abstained_unans += bool(out.get("abstain"))

    n_a, n_u = len(answerable), len(unanswerable)
    return {
        "n_answerable": n_a,
        "n_unanswerable": n_u,
        "n_answered": n_answered,
        "hallucinated_number_rate": round(n_hallucinated / max(n_answered, 1), 4),
        "n_hallucinated": n_hallucinated,
        "false_abstain_rate": round(false_abstain / max(n_a, 1), 4),
        "abstention_recall": round(abstained_unans / max(n_u, 1), 4),
        "blocked": blocked,
        "downgraded_to_abstain": downgraded,
        "retried": retried,
        "examples": examples,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m finrag.eval.ablate")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    evalset = load_jsonl(EVALSET_PATH)
    chunks = load_jsonl(CHUNKS_PATH)
    items = [i for i in evalset if i.get("split") == args.split]
    answerable = [i for i in items if i["kind"] == "answerable"]
    unanswerable = [i for i in items if i["kind"] == "unanswerable"]
    if not answerable or not unanswerable:
        raise SystemExit(f"REFUSED: need both slices, got {len(answerable)}/{len(unanswerable)}")
    chunk_text = {c["chunk_id"]: c["text"] for c in chunks}

    report = {"split": args.split, "k": args.k, "arms": {}}
    for name in ("rag_noenforce", "rag"):
        system = get_system(name, chunks)
        report["arms"][name] = run_arm(system, answerable, unanswerable, chunk_text, args.k)
        a = report["arms"][name]
        print(f"[{name}] hallucinated_number_rate={a['hallucinated_number_rate']:.3f} "
              f"({a['n_hallucinated']}/{a['n_answered']} answered)  "
              f"abstention_recall={a['abstention_recall']:.3f}  "
              f"false_abstain={a['false_abstain_rate']:.3f}", flush=True)

    off = report["arms"]["rag_noenforce"]["hallucinated_number_rate"]
    on = report["arms"]["rag"]["hallucinated_number_rate"]
    report["delta"] = {
        "hallucinated_number_rate_off": off,
        "hallucinated_number_rate_on": on,
        "absolute_reduction": round(off - on, 4),
        "relative_reduction": round((off - on) / off, 4) if off else None,
    }
    out_path = Path(args.out or ROOT / "eval" / f"ablation_{args.split}.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["delta"], indent=2))
    print(f"report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
