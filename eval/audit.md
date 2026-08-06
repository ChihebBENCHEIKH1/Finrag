# Eval-set hand audit

Gate (protocol §1): 30 answerable items sampled with SEED=17 are read in full
against their gold spans and surrounding context (`eval/audit_sample.md`).
Defect classes: WRONG-GOLD, AMBIGUOUS (multiple defensible answers),
LEAKY (answerable without the filing), NOT-SELF-CONTAINED,
NOT-FROM-SPAN. Gold-phrasing bias (question parrots span wording) is tallied
separately — it biases lexical retrievers upward but does not make an item
wrong. Defect rate ≤ 10% passes; above that, one regeneration with a
tightened rubric (pre-registered).

## Audit #1 — generation v1 (2026-08-06, generator gemini-2.5-flash)

Set: 119 valid answerable items (120 planned; one NVDA multi-span slot went
unfilled after its candidate pool exhausted — recorded in gen_rejects.json).
58/177 candidate generations were auto-rejected before any human look,
mostly for non-verbatim quotes (46).

| qid | c/type | verdict | note |
|---|---|---|---|
| a-0004 | AAPL/factual | OK | open-ended phrasing, but maps to one sentence |
| a-0008 | AAPL/factual | OK* | document-structure question (MD&A coverage) — legal but weak; ban ahead |
| a-0015 | AAPL/multi | OK | answerable from one span — multi intent not realized |
| a-0018 | AAPL/table | OK | gold lacks units ("1,498"); judge normalizes |
| a-0023 | AAPL/table | OK | prior-year column read correctly |
| a-0032 | ADBE/factual | OK | |
| a-0033 | ADBE/factual | **LEAKY** | ASC 606 boilerplate; answerable by any GAAP reader |
| a-0036 | ADBE/factual | OK | |
| a-0038 | ADBE/multi | **LEAKY** | "who owns the Acrobat trademark" is world knowledge |
| a-0039 | ADBE/multi | OK | single-span in practice |
| a-0041 | ADBE/table | OK | |
| a-0047 | ADBE/table | OK | |
| a-0050 | COST/factual | OK | asks worldwide rate; span holds two rates, question disambiguates |
| a-0052 | COST/factual | **AMBIGUOUS** | "one factor" from a four-item list; any list member is defensible |
| a-0054 | COST/factual | OK | |
| a-0065 | COST/table | OK | |
| a-0067 | COST/table | OK | AFS fair-value column read correctly |
| a-0070 | COST/table | **WRONG-GOLD** | asks income tax *expense*; gold $10,818 is *pretax income* (real expense $2,719 = 25.1% × 10,818, cf. a-0071) |
| a-0071 | COST/table | OK | the correct twin of a-0070 |
| a-0082 | MSFT/factual | OK | FY2025 picked correctly from 3-year sentence |
| a-0085 | MSFT/multi | OK | awkward "given that" construction; $3.6T fully supported by quote2 |
| a-0088 | MSFT/multi | OK | |
| a-0091 | MSFT/table | OK | fair-value column confirmed |
| a-0093 | MSFT/table | OK | |
| a-0095 | MSFT/table | OK | |
| a-0096 | MSFT/table | OK | |
| a-0099 | NVDA/factual | OK | |
| a-0104 | NVDA/factual | OK* | rebates-as-revenue-reduction is near-standard GAAP; borderline leak, kept |
| a-0111 | NVDA/multi | OK | |
| a-0118 | NVDA/table | OK | |

**Defects: 4/30 = 13.3% (WRONG-GOLD 1, AMBIGUOUS 1, LEAKY 2).**
**Gate: FAILED (> 10%) → regeneration with tightened rubric, per protocol.**

Systematic findings feeding the rubric tightening:

1. Open-list questions ("what is one factor…") make gold non-unique → ban;
   require unique-answer questions.
2. Accounting-policy boilerplate (revenue recognition, rebate treatment) is
   answerable without the filing → ban explicitly.
3. Brand/world-knowledge questions (trademark ownership) → ban explicitly.
4. Document-structure questions (what a section covers) → extend the banned
   list with "Form 10-K"/"MD&A"/"this report" phrasings.
5. Multi items usually collapse to single-span answerable; keep the type but
   expect it to behave like factual (tracked, not hidden). Table questions
   necessarily reuse row/column wording to identify the cell — counted as
   acceptable phrasing overlap, distinct from prose parroting (5/119 prose
   items auto-flagged with 6-gram overlap by scripts/preaudit_flags.py).

## Audit #2 — after the one pre-registered regeneration (tightened rubric)

The rubric added: unique-answer requirement (no "one factor" questions), an
explicit ban on GAAP boilerplate and brand trivia, a ban on
document-structure questions, and exact row+column naming for tables.
Result on the fresh seeded 30-sample: **5/30 = 16.7% — WORSE.**

| qid (v2) | verdict | note |
|---|---|---|
| a-0008 | **LEAKY** | "estimates form the basis for…" — critical-accounting-estimates boilerplate |
| a-0032 | **AMBIGUOUS** | "one of ADBE's primary uses of cash" — open list survived as "one of" |
| a-0039 | **AMBIGUOUS** | "some of the potential negative consequences" — same class |
| a-0070 | **WRONG-GOLD** | identical COST error as v1: pretax income golded as tax expense |
| a-0104 | **LEAKY** | rebates/MDF boilerplate — generated despite being the banned example |
| (25 others) | OK | incl. full-list questions now correctly asking for complete lists |

Root cause of the repeated a-0070: the generator received table chunks
WITHOUT their captions — the caption "Income before income taxes is
comprised of the following:" is metadata on the chunk, so the model saw a
bare Domestic/Foreign/Total grid and guessed its meaning.

Protocol position: the one regeneration is spent; 16.7% is between the 10%
gate and R3's 20% shrink trigger. Escalation chosen: **hand-curation** (the
R3 direction) — audit findings converted to corpus-wide rules, never applied
only to the audited sample (cleaning just the sample would bias the measured
rate):

1. drop open-list questions (regex on question text) — 3 dropped;
2. drop boilerplate-quote items (regex on gold quotes) — 2 dropped;
3. **hand arithmetic check of ALL 40 table items** (gold cell vs chunk rows
   and caption, `scripts/curate_evalset.py` + review sheet): 4 wrong golds
   found and dropped — the COST pretax/expense confusion, an MSFT
   unrealized-loss subtotal golded as total holdings, an NVDA investment-
   maturity schedule golded as "contractual obligations", an NVDA current
   tax expense golded as "taxes paid". 36/40 table golds verified correct,
   including two-section derivative tables and twin-column layouts.

## Audit #3 — curated set (fresh seeded 30-sample, full hand read)

**2/30 = 6.7% defects → gate PASSES (≤ 10%).**

- a-0054: **LEAKY** — "financial statements are the responsibility of
  management" is the PCAOB audit-opinion template. Excised corpus-wide by a
  new boilerplate rule.
- a-0091: **LEAKY** — "what type of AI involves multiple models
  collaborating" = the definition of agentic AI, general knowledge. Dropped
  by qid.
- 28/30 OK. Borderline items kept with notes: TSR-period end date (deducible
  from fiscal calendar), Microsoft product-category list (partially
  guessable), COST "foreign taxes, net" (relies on the 'net' qualifier).
  Multi items now include at least one true cross-span synthesis (a-0082).

Both found defects were removed after measurement (drop lists are keyed to
the evalset revision they were applied to). Residual defect estimate for the
frozen set: ~6.7% (Wilson 95% CI roughly 2–21% at n=30), reported as-is.

## Frozen eval set (after curation)

**147 items: 107 answerable (55 factual / 36 table / 16 multi; dev 40 /
test 67) + 40 unanswerable (dev 15 / test 25).** All 107 gold spans verified
byte-exact against the canonical markdown; qids unique. Plan targets were
120/80: the shortfall (candidate-pool exhaustion + curation drops) leaves
the core 100-answerable target satisfied; test-side Wilson intervals widen
by ~1 point. Recorded here and in the protocol CHANGES.

## Unanswerable verification (40 hand-written items)

Each item's collision patterns were grepped over all five documents
(`scripts/verify_unanswerable.py`): 17/40 zero hits; the other 23 reviewed
hit-by-hit — all hits are name collisions ("Intel" inside "intellectual
property", "AWS" inside "laws"), competitor mentions without financials, or
forward-looking notes (ADBE's segment change "effective Q1 fiscal 2026"
mentions no Q1 revenue). The asked fact is absent from the corpus in all 40
cases. One deliberate hard case kept: MSFT unearned-revenue recognition
schedule contains a $28,589M figure for the quarter ending 2026-09-30 —
adjacent to, but not answering, the future-segment-revenue question u-0035.
