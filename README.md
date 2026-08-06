# FinRAG — evaluation-driven RAG over 10-K filings, with guardrails

Hybrid-retrieval Q&A over five S&P-500 10-K filings where a deterministic
guardrail engine blocks ungrounded financial figures — and the eval predates
the system: a pre-registered question protocol whose deterministic tier reruns
on every commit, whose judged tier runs on demand, and whose test set is
touched at most three logged times.

> Status: M0 (corpus) and M1 (eval protocol + trivial baseline) complete.
> The system this eval grades (hybrid retrieval, generation, `enforce.py`)
> does not exist yet — that ordering is the point.

## Results

Numbers appear here only after they are produced by a committed command.

| Metric | Naive baseline (BM25 top-1 extractive) | Full system target | Measured by |
|---|---|---|---|
| Retrieval recall@5 (test n=80) | TBD (M1) | >= 0.85 | `make eval-retrieval` |
| Judged answer accuracy (test n=80, Wilson 95% CI) | TBD (M1) | >= 0.80 | `make eval-judged SPLIT=test PEEK=yes` |
| Hallucinated-number rate | measured with enforce off | <= 2% with enforce on | `make ablate-guardrails` (M4) |
| Citation precision | n/a | >= 0.85 | deterministic (M3+) |
| Abstention recall on 25 test unanswerables | TBD (M1) | >= 0.90 | same run, separate slice |
| Judged test-set peeks | — | <= 3, pre-registered | peek counter in `eval/report.json` |
| Total project API spend | — | <= $5.00 hard ceiling | `eval/costs.md` |

## How the numbers are made

See `eval/protocol.md` — metrics, dev/test split, tuning rules, the 3-peek
budget, and escalation ladders were all committed before any retrieval code
beyond the trivial baseline existed.

## Corpus

Five most-recent-fiscal-year 10-K filings (AAPL, MSFT, NVDA, COST, ADBE) from
SEC EDGAR. Exact accessions, page counts (counted, not assumed), and chunker
parameters: `configs/corpus.yaml`. Ingest provenance and the table-mangling
inspection: `data/INGEST_NOTES.md`.

## Reproduce

```
uv sync --frozen
make test              # unit tests, no network
make eval-retrieval    # deterministic tier on dev, $0, no API
make ingest-full       # rebuilds corpus from EDGAR (network; ~min, measured below)
```

## Hardware

All measurements in this repo were produced on:

- Intel Core i7-13700H (20 hardware threads, no AMX), 23 GiB RAM, Linux 6.8,
  CPU only — no GPU is used anywhere in this project.
- Python 3.11.15, dependencies pinned in `uv.lock`.
- `SEED=17` everywhere; LLM calls at temperature 0 through a committed
  prompt-hash cache (`results/cache/`).

## Limitations

Drafted in the plan, shipped verbatim here at M6. Highlights that already
apply: one model family fills three eval roles (measured, not waved away);
synthetic-eval circularity is reduced by a 30-item human audit, not
eliminated; n=80 gives roughly ±9-point Wilson intervals at p≈0.8.

## Repo map

```
configs/corpus.yaml      issuers, verified page counts, chunker params
data/corpus_md/          canonical markdown (committed; repro starts here)
data/chunks.jsonl        chunk records with char offsets into the markdown
src/finrag/              ingest.py chunk.py vertex.py cache.py baselines.py
src/finrag/eval/         make_evalset.py score.py judge.py report.py
eval/                    protocol.md evalset.jsonl audit.md judge_v1.md costs.md
results/                 run history + committed LLM response cache
tests/                   unit tests with fixtures (no network)
```

## License / provenance

MIT. Corpus documents are public SEC EDGAR filings, downloaded with a declared
User-Agent per EDGAR's fair-access policy; the derived markdown and chunks are
committed for reproducibility.
