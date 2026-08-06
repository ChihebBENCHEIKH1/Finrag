# API cost ledger

Hard ceiling for the whole project: **$5.00** (protocol §7). Every Vertex call
logs exact token counts and list-price cost to `results/spend.jsonl`
(committed); this file reconciles them per phase. Prices used
(USD per 1M tokens, Vertex list, recorded 2026-08): flash 0.30 in / 2.50 out;
flash-lite 0.10 / 0.40; pro 1.25 / 10.00. Thinking tokens bill as output;
generation runs with thinking budget 0.

| Phase | Purpose tag(s) | Fresh cost | Notes |
|---|---|---|---|
| M1 smoke | `smoke-test` | $0.000015 | endpoint + metering check |
| M1 eval-set generation | `evalset` | TBD | estimated before running; abort > $0.90 |
| M1 baseline judging (peek #1) | `judged/test/bm25` | TBD | |
| **Total so far** | | **see below** | |

Reconcile at any time:

    .venv/bin/python -c "from finrag.vertex import total_spend; print(f'${total_spend():.4f}')"
