# Ingest provenance and inspection record (M0)

## Provenance

EDGAR publishes 10-Ks as inline-XBRL HTML, not PDF. The pipeline renders each
primary document to Letter-size PDF with headless Chrome (`--print-to-pdf`,
no header/footer) — the standard way 10-K PDFs are produced — then parses the
PDFs with docling (layout + TableFormer, OCR off; digital-native text layer).
Downloads send the declared User-Agent required by EDGAR's fair-access policy.
Raw HTML and PDFs stay in `data/raw/` (gitignored, rebuildable); canonical
markdown and chunks are committed.

## Page counts (counted with pypdf on the rendered PDFs, never assumed)

| Doc | Form | Period end | Filed | Printed pages | md chars | chunks |
|---|---|---|---|---|---|---|
| AAPL | 10-K | 2025-09-27 | 2025-10-31 | 77 | 275,782 | 272 |
| MSFT | 10-K | 2026-06-30 | 2026-07-29 | 143 | 417,258 | 396 |
| NVDA | 10-K | 2026-01-25 | 2026-02-25 | 113 | 434,839 | 360 |
| COST | 10-K | 2025-08-31 | 2025-10-08 | 86 | 290,035 | 251 |
| ADBE | 10-K | 2025-11-28 | 2026-01-15 | 144 | 429,672 | 400 |
| **Total** | | | | **563** | 1,847,586 | **1,679** (301 tables) |

The plan's "~500 pages" claim measures as **563 pages**. Chunk tokens
(bge-small tokenizer): min 1 / median 164 / max 2,518. The 71 chunks under 10
tokens are genuine one-line 10-K items ("None.", "Not applicable."); the 44
chunks over 600 tokens are all atomic tables (kept whole by design — splitting
a financial table destroys lookups; the cost is embedder truncation on the
largest tables, to be measured in A2).

## Runtime (measured, single pass, i7-13700H under heavy competing load)

download ≈ 3–16 s/doc · chrome print 0–14 s/doc · docling 200–452 s/doc
(AAPL 310 / MSFT 326 / NVDA 252 / COST 200 / ADBE 452). Full `make
ingest-full` wall time ≈ 47 min in this run, of which docling ≈ 26 min; the
machine was concurrently saturated by an unrelated workload (load avg ~17–21
on 20 threads), so treat these as upper bounds.

## Table-mangling inspection (risk R7)

Method: seeded sample (SEED=17) of 40 chunks — 24 tables (oversampled: tables
are the risk) + 16 prose — each read in full (`data/inspection_sample.txt`),
plus structural heuristics (ragged rows, empty-cell share, split currency
cells) run over the sample AND over all 301 table chunks.

Findings:

- **Sampled 40: 0 garbled (0%).** Financial tables spot-read in full —
  AAPL consolidated shareholders' equity, ADBE 8-column equity rollforward,
  COST segment reporting — reproduce every figure, sign convention, and
  multi-level header correctly against the rendered PDFs.
- Corpus-wide heuristics flagged 5/301 tables; manual reading of all five:
  - COST-0070: **genuinely garbled** — the "Average Sales Per Warehouse"
    graphic (a chart, not a real table) became a header-repeated pseudo-table.
  - NVDA-0346: header row misaligned by one column (one empty year cell);
    data rows intact.
  - AAPL-0206, MSFT-0260, ADBE-0393: legitimate sparse/flattened two-level
    headers, not defects.
- Estimated true table-defect rate: **~2/301 ≈ 0.7%** (worst case counting
  both real findings), versus the 10% threshold that would trigger the
  EDGAR-HTML re-ingest fallback. **Decision: PDF path stays.**

## Known limitations recorded now

- Docling occasionally merges spanning headers into repeated cells; harmless
  for retrieval, cosmetic in display.
- Chart images render as image placeholders (`<!-- image -->`, excluded from
  chunks) or, in one case above, a pseudo-table.
- PDF bytes are not hash-stable across chrome runs (metadata timestamps), so
  reproducibility is anchored on the committed markdown/chunks and their
  sha256s in `configs/corpus.yaml`; `python -m finrag.ingest --verify`
  recomputes them.
