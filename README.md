# FinRAG — evaluation-driven RAG over 10-K filings, with guardrails

Hybrid-retrieval Q&A over five S&P-500 10-K filings (563 pages, counted)
where a deterministic guardrail engine will block ungrounded financial
figures — and the eval predates the system: a pre-registered protocol whose
deterministic tier runs on dev for $0, whose judged tier runs on demand, and
whose test set is touched at most three logged times (counter committed).

> Status: M0 (corpus) and M1 (eval protocol + audited eval set + trivial
> baselines) complete. The system this eval grades (hybrid retrieval,
> generation, `enforce.py`) does not exist yet — that ordering is the point.

## Results so far (every number produced by a committed command)

| Metric (test split) | BM25 top-1 extractive | No-retrieval (always abstain) | Full-system target | Measured by |
|---|---|---|---|---|
| Judged answer accuracy (n=67, Wilson 95%) | **0.567** [0.448, 0.679] | 0.0 [0, 0.054] | ≥ 0.80 | `make eval-judged SPLIT=test PEEK=yes` |
| Retrieval recall@5 | **0.731** | 0.0 | ≥ 0.85 | same run (inside the logged peek) |
| Retrieval MRR@10 | 0.570 | 0.0 | ≥ 0.70 (dev gate) | same run |
| Citation precision | 0.463 | n/a (no citations) | ≥ 0.85 | same run, deterministic |
| Abstention recall (n=25 unanswerable) | 0.0 | 1.0 | ≥ 0.90 | same run, deterministic slice |
| False-abstain rate on answerable | 0.0 | 1.0 | ≤ 5% | same run |
| Judged test peeks used | **1 / 3** | — | ≤ 3 | `results/peeks.json`, echoed in `eval/report.json` |
| Total project API spend | **$0.2209** | — | ≤ $5.00 | `results/spend.jsonl`, `eval/costs.md` |

Dev-split deterministic tier (CI tier, $0, no API): BM25 recall@5 **0.875**,
MRR@10 **0.752** (`make eval-retrieval`).

**Honest findings from M1** (these numbers are the point of measuring first):

- The trivial baseline is far stronger than the plan guessed (accuracy 0.57
  vs the predicted ~0.35; recall@5 0.73 vs ~0.65). Span-first synthetic
  questions inherit table line-item wording, which a lexical retriever eats
  for free — measured, recorded, and now the floor the real system must beat.
- The two baselines bracket the abstention problem exactly: BM25 never
  abstains (0.0 recall on unanswerables), no-retrieval always abstains
  (accuracy 0). The full system must beat both corners simultaneously.
- Judge canaries (two known-wrong answers that must be judged incorrect)
  passed on every run; a canary pass-through aborts the run by design.

## The eval set survived an audit trail, not a vibe check

119 span-first synthetic items → hand audit #1: **13.3% defects** (gate 10%)
→ one pre-registered regeneration with tightened rubric → audit #2: **16.7%,
worse** (the generator repeated the same wrong-gold: table chunks lacked
captions, so a bare Domestic/Foreign/Total grid was golded as tax expense
when it is pretax income) → hand-curation: corpus-wide rule drops + an
arithmetic check of **all 40 table golds** (4 semantically wrong cells
found) → audit #3: **6.7%, gate passed**. Frozen set: **107 answerable
(dev 40 / test 67) + 40 hand-written unanswerables (dev 15 / test 25)**,
every gold span verified byte-exact against the canonical markdown.
Full trail: `eval/audit.md`, `eval/protocol.md` (CHANGES).

## Corpus (M0, all counted — never assumed)

| Doc | Period end | Filed | Printed pages | Chunks |
|---|---|---|---|---|
| AAPL 10-K | 2025-09-27 | 2025-10-31 | 77 | 272 |
| MSFT 10-K | 2026-06-30 | 2026-07-29 | 143 | 396 |
| NVDA 10-K | 2026-01-25 | 2026-02-25 | 113 | 360 |
| COST 10-K | 2025-08-31 | 2025-10-08 | 86 | 251 |
| ADBE 10-K | 2025-11-28 | 2026-01-15 | 144 | 400 |
| **Total** | | | **563** | **1,679** (301 tables) |

EDGAR inline-XBRL HTML → headless-Chrome PDF (Letter) → docling (layout +
TableFormer, no OCR) → structure-aware chunks (450-token target, 60 overlap,
tables atomic) with exact char offsets into the canonical markdown — all
1,679 offsets verified to reproduce chunk text byte-exactly. Table-mangling
inspection (risk R7): 0/40 garbled in the seeded read sample; ~0.7% true
defect rate corpus-wide; PDF path stays. Details: `data/INGEST_NOTES.md`.

Measured ingest runtime: ~47 min wall for the full pipeline on this
machine while it was heavily loaded by an unrelated workload (docling
200–452 s/doc); treat as an upper bound. Chunker rerun verified
byte-identical (same `chunks.jsonl` sha256).

## How the numbers are made

`eval/protocol.md` — metrics, split, tuning rules, the 3-peek budget, judge
protocol with canaries, escalation ladders — was committed before the eval
set was generated and before any system code beyond the trivial baseline.
The peek gate is code, not policy: judged test runs refuse to start without
`PEEK=yes`, increment `results/peeks.json` before reading any test item,
and the deterministic tier refuses the test split outright.

## Reproduce

```
uv sync --frozen
make test              # 33 unit tests, no network
make eval-retrieval    # deterministic dev tier, $0, no API
make ingest-full       # rebuild corpus from EDGAR (network, ~25-45 min)
```

Judged reruns replay offline from the committed prompt-hash cache
(`results/cache/`, 400+ entries): $0 and deterministic.

## Hardware

- Intel Core i7-13700H (20 threads, no AMX), 23 GiB RAM, Linux 6.8, CPU
  only — no GPU anywhere in this project.
- Python 3.11.15; every dependency pinned in `uv.lock` (torch forced onto
  the CPU wheel index — the default PyPI build drags ~5 GB of CUDA).
- SEED=17 everywhere; LLM calls at temperature 0, thinking budget 0.

## Limitations (already true at M1)

- One model family fills three eval roles (question writer / future
  generator / judge — all Gemini). The self-preference channel will be
  measured (cross-family second judge at M4), not waved away.
- Synthetic-eval circularity is reduced by 3 hand audits (90 item-reads)
  and a 40-table arithmetic check, not eliminated: ~6.7% residual defect
  rate (n=30, Wilson CI roughly 2–21%) is carried, not hidden.
- Gold-phrasing bias is real and quantified: span-first questions share
  wording with their evidence, inflating lexical-retrieval floors.
- n=67 test answerable gives ±~11-point Wilson intervals; fine for ranking
  arms via paired tests, too coarse for <5-point deltas.
- The corpus is 5 large-cap US 10-Ks, digital-native PDFs; nothing here
  transfers to scanned enterprise documents without re-measurement.

## Repo map

```
configs/corpus.yaml      issuers, verified page counts, chunker params, hashes
data/corpus_md/          canonical markdown (committed; repro starts here)
data/chunks.jsonl        1,679 chunks with exact char offsets
data/INGEST_NOTES.md     provenance, runtime, table-mangling inspection
src/finrag/              edgar.py ingest.py chunk.py vertex.py cache.py baselines.py
src/finrag/eval/         make_evalset.py metrics.py score.py judge.py report.py
eval/                    protocol.md evalset.jsonl audit.md judge_v1.md costs.md
results/                 run history, peeks.json, spend.jsonl, cache/ (committed)
scripts/                 inspection + curation tooling (audit trail)
tests/                   33 unit tests with fixtures (no network)
```

## License / provenance

MIT. Corpus documents are public SEC EDGAR filings, downloaded with the
declared User-Agent required by EDGAR's fair-access policy; derived markdown
and chunks are committed for reproducibility.
