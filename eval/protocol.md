# Evaluation protocol (pre-registered)

Committed before the eval set was generated and before any retrieval system
beyond the trivial baseline existed. Changes to this file after that point
are visible in git history; substantive changes require a dated CHANGES entry
at the bottom explaining why.

## 1. Eval set

- **120 answerable questions** over the 5-filing corpus (`configs/corpus.yaml`),
  generated span-first: an evidence region of the canonical markdown is sampled
  (seeded, SEED=17), the question/gold answer are written against that region,
  and the gold evidence is stored as **character-offset span(s)** in
  `data/corpus_md/*.md` plus the verbatim quote. Spans are validated
  programmatically: the quote must reproduce exactly at the recorded offsets.
- Target mix (realized mix recorded in `eval/evalset.jsonl` and audited):
  single-passage factual, table-lookup numeric, and multi-passage items.
- **40 unanswerable questions**, hand-written: wrong-company facts, metrics
  the filings do not disclose, and post-period events. Each is grep-verified
  against the corpus before admission.
- Generator for answerable items: `gemini-2.5-flash` (Vertex, temp 0, seeded
  span sampling; one-time cost logged in `results/spend.jsonl`). The plan
  budgeted `gemini-2.5-pro`; flash was substituted at M1 to stay inside this
  round's $1 API budget — a cheaper writer makes questions *easier* to
  distrust, which is what the audit gate is for.
- **Audit gate:** 30 of 120 answerable items (seeded sample) are hand-checked
  in `eval/audit.md` for: wrong/ambiguous gold, question not answerable from
  the span, answerable without the document (leaky), and gold-phrasing bias
  (question parrots span wording). Defect rate ≤ 10% passes; > 10% triggers
  one regeneration with a tightened rubric; > 20% after regeneration shrinks
  the set to hand-curated items only (risk R3).

## 2. Split and peek budget

- Seeded split (SEED=17), stratified by company × question type:
  answerable 40 dev / 80 test; unanswerable 15 dev / 25 test.
- **All tuning happens on dev.** Every threshold, prompt change, retriever
  parameter, and guardrail setting is chosen using dev numbers only.
- **The judged test set is evaluated at most 3 times, ever:**
  1. M1 — trivial-baseline scoring (this milestone),
  2. M4 — the pre-registered ablation campaign (one batch),
  3. M6 — final rerun, only if anything changed since M4.
- Mechanics: `make eval-judged SPLIT=test` refuses to run without `PEEK=yes`;
  a run that starts increments `results/peeks.json` (count + timestamp + git
  SHA + purpose) before any test item is read, and the counter is embedded in
  every `eval/report.json`. The deterministic retrieval tier runs on **dev
  only**; test retrieval numbers are computed exclusively inside a logged
  judged peek. Exceeding the budget raises and no numbers are produced.

## 3. Metrics (exact definitions: `src/finrag/eval/metrics.py`)

- **Gold-chunk rule:** a chunk is gold for an item iff it covers ≥ 60% of at
  least one gold span (character overlap / span length, same document).
- **recall@5** — fraction of answerable items with ≥ 1 gold chunk in the top 5.
- **precision@5** — mean over items of |gold ∩ top-5| / 5.
- **MRR@10** — mean reciprocal rank of the first gold chunk in the top 10.
- **Judged accuracy** — over ALL answerable items in the split: judge-correct
  answers / n. Abstentions on answerable items count as incorrect without a
  judge call (false abstain). Wilson 95% CI reported alongside.
- **Abstention recall** — abstained / n over unanswerable items. Answering an
  unanswerable item is a failure on this slice; no judge call is made.
- **Citation precision** — |cited ∩ gold| / |cited| per item, mean over items
  that cite ≥ 1 chunk (deterministic set arithmetic).
- **Hallucinated-number rate** (M4) — fraction of answers containing a number
  absent (after normalization, 3 significant figures) from cited chunks;
  human-anchored on the 30-item audit slice.

## 4. Judge protocol

- Judge: `gemini-2.5-flash`, temperature 0, thinking budget 0, JSON verdict
  with a quote requirement; prompt versioned at `eval/judge_v1.md` and its
  hash recorded in every report.
- **Canaries:** every judged run first judges 2 known-wrong answers
  (`eval/canaries.json`); if either is marked correct the run aborts.
- Every judge call goes through the committed prompt-hash cache
  (`results/cache/`): reruns are offline and $0.
- **Second judge (M4):** llama-3.3-70b on Groq re-judges all 80 test answers
  from the same cache. Requirements: Cohen's kappa ≥ 0.75 AND the two judges'
  accuracy estimates within 5 points. Escalation ladder (risk R5): tighten the
  rubric to quote-required binary → if still failing, hand-label all 80 test
  items and report human numbers as headline.

## 5. Pre-registered targets (full system; baselines set the floor at M1)

| Metric | Target | Split |
|---|---|---|
| Retrieval recall@5 | ≥ 0.85 | test n=80 |
| MRR@10 | ≥ 0.70 | dev (M2 gate) |
| Judged accuracy | ≥ 0.80 (Wilson CI reported) | test n=80 |
| Citation precision | ≥ 0.85 | test |
| Abstention recall | ≥ 0.90 (≥ 23/25) | test n=25 |
| False-abstain rate on answerable | ≤ 5% | test |
| Hallucinated-number rate, enforce on | ≤ 2% (human-anchored) | audit slice |
| G3 false-block rate | ≤ 5% dev, else derived-figure policy → warn-and-log (R4) | dev |
| p50 end-to-end latency | < 3 s | n=50, one machine |
| Judged test peeks | ≤ 3 | — |
| Total API spend | ≤ $5.00 hard ceiling (~$2.25 target) | — |

Baseline expectations (measured at M1, recorded in the README whatever they
turn out to be): BM25 top-1 extractive dev recall@5 ≥ 0.55 sanity floor;
judged test accuracy expected ≈ 0.35; abstention recall ≈ 0 (it always
answers). The no-retrieval baseline always abstains: accuracy 0 on
answerable, abstention recall 1.0 — the two degenerate corners the real
system has to beat simultaneously.

## 6. Trivial baselines (frozen definitions)

- **bm25**: BM25 (bm25s, default English tokenization, no stemmer) over raw
  chunk texts; retrieve top-k; answer = full text of the top-1 chunk; cites
  that chunk; never abstains.
- **noretrieval**: retrieves nothing; always returns the canonical abstention
  string `"I cannot answer this from the filings in this corpus."`.

## 7. Cost rules

- Hard ceiling $5.00 for the whole project; every Vertex call logs tokens and
  list-price cost to `results/spend.jsonl`; every report embeds the fresh
  (non-cached) cost of its run; `eval/costs.md` reconciles per phase.
- Judged runs refuse to start once the ceiling is reached. This round
  (eval-set generation + baseline judging) is additionally capped at $1.00,
  estimated before any call is made.

## CHANGES

- 2026-08-06 (M1, before any judged run): final eval-set counts deviate from
  the §1 targets. Generation landed 119/118 valid items in two passes
  (candidate-pool exhaustion on NVDA multi); audit #1 measured 13.3% defects
  (> 10% gate) → the one pre-registered regeneration ran; audit #2 measured
  16.7% → escalated to hand-curation per the R3 direction (corpus-wide rule
  drops + arithmetic check of all 40 table golds, 4 wrong golds found);
  audit #3 on the curated set measured 6.7% → gate passed. Frozen set:
  **107 answerable (dev 40 / test 67) + 40 unanswerable (dev 15 / test 25)**
  versus the planned 120/80+40. Test-side Wilson intervals widen by ~1 point
  (n=67 vs 80). The full trail is in eval/audit.md; judged-test peek budget
  and all other rules unchanged.
