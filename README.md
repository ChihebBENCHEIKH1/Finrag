# FinRAG — evaluation-driven RAG over 10-K filings, with guardrails

Retrieval-augmented Q&A over five S&P-500 10-K filings (563 pages, counted)
with a deterministic guardrail engine that blocks ungrounded financial
figures — and the eval predates the system: a pre-registered protocol whose
deterministic tier runs on dev for $0, whose judged tier runs on demand, and
whose test set is touched at most three logged times (counter committed).

[How I evaluated RAG retrieval on financial filings](https://www.chihebbencheikh.com/case-studies/finrag-retrieval-evaluation/)

> Status: M0–M3 complete (corpus, eval protocol + audited eval set,
> retrieval comparison, generation + `enforce.py`). The eval was committed
> before the system it grades — that ordering is the point, and it is what
> made the findings below findable.

## Headline: three of five pre-registered targets missed

Test split, n=67 answerable / 25 unanswerable. Peek **2 of 3**, logged.

| Metric | Target | Dev | **Test** | |
|---|---|---|---|---|
| Judged accuracy (Wilson 95%) | ≥ 0.80 | 0.850 | **0.702** [0.583, 0.798] | ✗ |
| Abstention recall | ≥ 0.90 | 1.000 | **0.960** [0.805, 0.993] | ✓ |
| Citation precision | ≥ 0.85 | 0.886 | **0.789** | ✗ |
| Retrieval recall@5 | ≥ 0.85 | 0.875 | **0.731** | ✗ |
| False-abstain rate | ≤ 0.05 | 0.125 | **0.209** | ✗ |
| Hallucinated-number rate | ≤ 0.02 | **0.000** | audited | ✓ |
| Total API spend | ≤ $5.00 | | **$0.31** | ✓ |

The targets were written before the eval set was generated and before any
system existed. They are reported as missed because they were missed.

## Three findings worth more than the targets

**1. The BM25 baseline beat dense retrieval — and beat the hybrid.**
Dev recall@5: BM25 **0.875**, RRF hybrid 0.825, dense (bge-small) 0.550.
Fusing a strong retriever with a weak one produced the strong one, damaged:
RRF weights by rank alone, so a chunk the weak system ranks 1st contributes
`1/61` whether or not that system is usually wrong. Financial questions quote
the filing's own vocabulary, which is the regime lexical search is already
near-optimal in. Full write-up: `eval/RESULTS-M2.md`.

**2. The hallucination guardrail caught zero hallucinations — and blocked
32.5% of correct answers until it was debugged.** With enforcement off, the
generator emitted 56 figures across 35 answers and fabricated **none**. The
guardrail's measured contribution was negative, then zero. The root cause of
the false blocks is properly financial: **10-K tables declare units in a
column header**, so the cell reads `11,205` while the correct answer reads
`$11,205 million` — the figure a naive grounding check looks for does not
exist in the document. Audit of all 8 borderline cases: `eval/audit_g3.md`.

**3. The dev→test gap is retrieval, and it is provably not overfitting.**
BM25 has no tuned parameters, and finding 1 is why it is the shipped
retriever. The loss concentrates in table-lookup questions (dev 0.857 → test
0.636); test recall@1 is 0.463, so the correct chunk is not the top hit for
over half of test items. `eval/RESULTS-M3.md`.

Judge canaries (two known-wrong answers that must be judged incorrect) passed
on every run; a canary pass-through aborts the run by design.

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
make test              # 88 unit tests, no network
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

## Limitations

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
                         retrieval.py embed.py generate.py enforce.py
src/finrag/eval/         make_evalset.py metrics.py score.py judge.py report.py
eval/                    protocol.md evalset.jsonl audit.md judge_v1.md costs.md
                         RESULTS-M2.md RESULTS-M3.md audit_g3.md
results/                 run history, peeks.json, spend.jsonl, cache/ (committed)
scripts/                 inspection + curation tooling (audit trail)
tests/                   88 unit tests with fixtures (no network)
```

## License / provenance

MIT. Corpus documents are public SEC EDGAR filings, downloaded with the
declared User-Agent required by EDGAR's fair-access policy; derived markdown
and chunks are committed for reproducibility.

## Running the judged tier yourself

The deterministic tier, the 88-test guardrail suite, and every cached judged
rerun need no account and no network. Only fresh judged runs call Vertex:

    export FINRAG_GCP_PROJECT=your-gcp-project   # nothing is hardcoded
    PEEK=yes make eval-judged SPLIT=test BASELINE=rag

No API keys are used anywhere in this repo — auth is a short-lived ADC access
token from `gcloud auth print-access-token`, so there is no credential to
commit, rotate, or leak.
