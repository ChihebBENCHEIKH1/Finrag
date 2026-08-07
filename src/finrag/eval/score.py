"""Scoring CLI — the harness that grades every system in this repo.

Tiers:
- retrieval (deterministic, $0, no API): recall@k, precision@k, MRR@10 on the
  DEV split only. Test-split retrieval numbers are produced exclusively inside
  a logged judged peek, so the test set cannot be tuned against for free.
- judged: deterministic slice rules + LLM judge on non-abstained answerable
  items. SPLIT=test requires PEEK=yes and increments the logged peek counter
  BEFORE any test item is read.

Deterministic slice rules (pre-registered in eval/protocol.md):
- abstained answerable  -> incorrect (false abstain), no judge call
- abstained unanswerable -> correct abstention, no judge call
- answered unanswerable -> failure on the abstention slice, no judge call
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from finrag.eval import metrics
from finrag.eval.judge import JUDGE_MODEL, Judge, judge_prompt_sha
from finrag.eval.report import load_peeks, record_peek, write_report
from finrag.vertex import cost_usd, total_spend

ROOT = Path(__file__).resolve().parents[2].parent
EVALSET_PATH = ROOT / "eval" / "evalset.jsonl"
# eval/unanswerable.jsonl is the hand-written SOURCE for the unanswerable
# items; all 40 are already merged into evalset.jsonl with splits assigned
# (15 dev / 25 test). Loading both double-counts that slice.
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"

SPEND_CEILING_USD = 5.00


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def get_system(name: str, chunks: list[dict]):
    # Lazy: these modules are committed after this harness, and `retrieval`
    # additionally pulls in torch, which the trivial baselines must not need.
    from finrag import baselines, generate, retrieval

    if name in generate.known():
        return generate.get(name, chunks)
    if name in retrieval.known():
        return retrieval.get(name, chunks)
    return baselines.get(name, chunks)


def eval_retrieval(items: list[dict], chunks: list[dict], system, k: int) -> dict:
    rec, prec, mrr, rec1 = [], [], [], []
    per_qtype: dict[str, list[float]] = {}
    for item in items:
        gold = metrics.gold_chunk_ids(item, chunks)
        retrieved = system.retrieve(item["question"], max(k, 10))
        rec.append(metrics.recall_at_k(retrieved, gold, k))
        rec1.append(metrics.recall_at_k(retrieved, gold, 1))
        prec.append(metrics.precision_at_k(retrieved, gold, k))
        mrr.append(metrics.mrr_at_k(retrieved, gold, 10))
        per_qtype.setdefault(item.get("qtype", "?"), []).append(rec[-1])
    n = len(items)
    hits = int(sum(rec))
    lo, hi = metrics.wilson_ci(hits, n)
    return {
        "n": n,
        f"recall@{k}": round(metrics.mean(rec), 4),
        f"recall@{k}_wilson95": [round(lo, 4), round(hi, 4)],
        "recall@1": round(metrics.mean(rec1), 4),
        f"precision@{k}": round(metrics.mean(prec), 4),
        "mrr@10": round(metrics.mean(mrr), 4),
        "recall_by_qtype": {q: round(metrics.mean(v), 4) for q, v in sorted(per_qtype.items())},
    }


def eval_judged(items: list[dict], chunks: list[dict], system, k: int, purpose: str) -> dict:
    judge = Judge(purpose=purpose)
    canaries = judge.run_canaries()

    answerable = [i for i in items if i["kind"] == "answerable"]
    unanswerable = [i for i in items if i["kind"] == "unanswerable"]

    # The abstention slice is the headline guardrail metric, so an empty one is
    # a broken run, not a zero. The two kinds live in separate files and were
    # briefly joinable only by accident; assert rather than report 0/0.
    if not answerable or not unanswerable:
        raise SystemExit(
            f"REFUSED: judged run needs both slices, got {len(answerable)} answerable "
            f"and {len(unanswerable)} unanswerable — check the split assignment"
        )

    correct = 0
    false_abstain = 0
    cit_precisions: list[float] = []
    details: list[dict] = []
    for item in answerable:
        out = system.answer(item["question"], k)
        gold = metrics.gold_chunk_ids(item, chunks)
        cp = metrics.citation_precision(out.get("citations", []), gold)
        if cp is not None:
            cit_precisions.append(cp)
        if out.get("abstain"):
            false_abstain += 1
            verdict = {"correct": False, "reason": "abstained on answerable (deterministic rule)"}
        else:
            gold_quote = item.get("gold_quote", "")
            if item.get("gold_quote2"):
                gold_quote += "\n---\n" + item["gold_quote2"]
            verdict = judge.judge_one(
                item["question"], item["gold_answer"], gold_quote, out["answer"]
            )
        correct += bool(verdict["correct"])
        details.append({"qid": item["qid"], "correct": bool(verdict["correct"]),
                        "abstained": bool(out.get("abstain")),
                        "citation_precision": cp,
                        "reason": verdict.get("reason", "")[:200]})

    abstained_unans = 0
    for item in unanswerable:
        out = system.answer(item["question"], k)
        abstained_unans += bool(out.get("abstain"))
        details.append({"qid": item["qid"], "correct_abstain": bool(out.get("abstain"))})

    n_a, n_u = len(answerable), len(unanswerable)
    lo, hi = metrics.wilson_ci(correct, n_a)
    fresh_cost = cost_usd(JUDGE_MODEL, judge.fresh_tok_in, judge.fresh_tok_out)
    retrieval = eval_retrieval(answerable, chunks, system, k)
    return {
        "canaries": canaries,
        "judge_model": JUDGE_MODEL,
        "judge_prompt_sha": judge_prompt_sha(),
        "answerable": {
            "n": n_a,
            "accuracy": round(correct / n_a, 4) if n_a else None,
            "accuracy_wilson95": [round(lo, 4), round(hi, 4)],
            "false_abstain_rate": round(false_abstain / n_a, 4) if n_a else None,
            "citation_precision_mean": round(metrics.mean(cit_precisions), 4)
            if cit_precisions else None,
        },
        "unanswerable": {
            "n": n_u,
            "abstention_recall": round(abstained_unans / n_u, 4) if n_u else None,
            "abstention_recall_wilson95": [
                round(x, 4) for x in metrics.wilson_ci(abstained_unans, n_u)
            ] if n_u else None,
        },
        "retrieval": retrieval,
        "judge_calls": judge.calls,
        "judge_cache_hits": judge.cache_hits,
        "cost_usd_fresh": round(fresh_cost, 4),
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["retrieval", "judged"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--baseline", default="bm25",
                    help="system name(s) in finrag.baselines registry; comma-separated "
                         "systems share ONE logged peek on judged test runs")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--purpose", default=None, help="logged reason for a test peek")
    args = ap.parse_args(argv)

    if args.tier == "retrieval" and args.split == "test":
        print("REFUSED: deterministic retrieval metrics on the test split are only "
              "produced inside a logged judged peek (eval/protocol.md).", file=sys.stderr)
        return 2
    if args.tier == "judged" and args.split == "test":
        if os.environ.get("PEEK") != "yes":
            peeks = load_peeks()
            print(f"REFUSED: judged test evaluation requires PEEK=yes. "
                  f"Peeks used so far: {peeks['count']}/{peeks['budget']} "
                  f"(eval/protocol.md pre-registers 3).", file=sys.stderr)
            return 2
        record_peek(args.purpose or f"judged run of baseline={args.baseline}", args.split)

    spent = total_spend()
    if spent >= SPEND_CEILING_USD:
        print(f"REFUSED: project spend ${spent:.2f} >= ceiling ${SPEND_CEILING_USD:.2f}",
              file=sys.stderr)
        return 3

    evalset = load_jsonl(EVALSET_PATH)
    chunks = load_jsonl(CHUNKS_PATH)
    items = [i for i in evalset if i["split"] == args.split]
    names = [n.strip() for n in args.baseline.split(",") if n.strip()]

    if args.tier == "retrieval":
        system = get_system(names[0], chunks)
        answerable = [i for i in items if i["kind"] == "answerable"]
        result = eval_retrieval(answerable, chunks, system, args.k)
        payload = {"tier": "retrieval", "split": args.split, "system": names[0],
                   "k": args.k, "metrics": result, "cost_usd_fresh": 0.0}
        write_report(payload)
        print(f"[retrieval/{args.split}] system={names[0]} n={result['n']} "
              f"recall@{args.k}={result[f'recall@{args.k}']} "
              f"mrr@10={result['mrr@10']} precision@{args.k}={result[f'precision@{args.k}']}")
    else:
        all_metrics, all_details, cost = {}, {}, 0.0
        for name in names:
            system = get_system(name, chunks)
            result = eval_judged(items, chunks, system, args.k,
                                 purpose=f"judged/{args.split}/{name}")
            all_metrics[name] = {k2: v for k2, v in result.items() if k2 != "details"}
            all_details[name] = result["details"]
            cost += result["cost_usd_fresh"]
            a, u = result["answerable"], result["unanswerable"]
            print(f"[judged/{args.split}] system={name} "
                  f"accuracy={a['accuracy']} CI95={a['accuracy_wilson95']} (n={a['n']}) "
                  f"abstention_recall={u['abstention_recall']} (n={u['n']}) "
                  f"retrieval recall@{args.k}={result['retrieval'][f'recall@{args.k}']} "
                  f"cost_fresh=${result['cost_usd_fresh']}")
        payload = {"tier": "judged", "split": args.split, "system": ",".join(names),
                   "k": args.k, "metrics": all_metrics, "details": all_details,
                   "cost_usd_fresh": round(cost, 4)}
        write_report(payload)
    print(f"report: eval/report.json | total project spend: ${total_spend():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
