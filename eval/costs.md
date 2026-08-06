# API cost ledger

Hard ceiling for the whole project: **$5.00** (protocol §7); this round (M0+M1)
was additionally capped at $1.00. Every Vertex call logs exact token counts
and list-price cost to `results/spend.jsonl` (committed); this file
reconciles them per phase. Prices used (USD per 1M tokens, Vertex list,
recorded 2026-08): flash 0.30 in / 2.50 out; flash-lite 0.10 / 0.40;
pro 1.25 / 10.00. Thinking tokens bill as output; all calls run with
thinking budget 0, temperature 0.

| Phase | Purpose tag(s) | Calls | Fresh cost |
|---|---|---|---|
| M1 endpoint smoke test | `smoke-test` | 1 | $0.000015 |
| M1 eval-set generation v1 | `evalset` | 177 | $0.0911 |
| M1 eval-set regeneration v2 (tightened rubric) | `evalset` | 182 | $0.1025 |
| M1 baseline judging, test peek #1 (canaries + 67 items) | `judged/test/bm25` | 69 | $0.0273 |
| **Total (M0+M1)** | | 429 | **$0.2209** |

M0 (corpus ingest) used no paid APIs. Estimates were printed before each
generation run (`--dry-run` supported) and runs abort above `--max-cost`.
The committed prompt-hash cache (`results/cache/`) replays every one of
these calls offline for $0.

Reconcile at any time:

    .venv/bin/python -c "from finrag.vertex import total_spend; print(f'${total_spend():.4f}')"
