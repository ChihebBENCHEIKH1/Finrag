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
