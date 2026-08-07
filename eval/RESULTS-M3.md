# M3 — full system on the held-out test set

Test peek **2 of 3**, logged in `eval/report.json` with git SHA and purpose.
Thresholds were frozen before this run; nothing below was tuned on test.

## Headline: three of five pre-registered targets missed

| Metric | Target | Dev | **Test (n=67 / 25)** | |
|---|---|---|---|---|
| Judged accuracy | ≥ 0.80 | 0.850 | **0.7015** [0.583, 0.798] | ✗ |
| Abstention recall | ≥ 0.90 | 1.000 | **0.960** [0.805, 0.993] | ✓ |
| Citation precision | ≥ 0.85 | 0.886 | **0.789** | ✗ |
| Retrieval recall@5 | ≥ 0.85 | 0.875 | **0.731** | ✗ |
| False-abstain rate | ≤ 0.05 | 0.125 | **0.209** | ✗ |
| Hallucinated-number rate | ≤ 0.02 | 0.000 | see `audit_g3.md` | ✓ |

Judge canaries: both known-wrong answers correctly marked wrong. Total project
spend to date: **$0.31** against a $5.00 ceiling.

The targets were written before the eval set was generated and before any
system existed. They are reported as missed because they were missed. A target
adjusted after seeing the number it failed is not a target.

## The dev→test gap is retrieval, and it is not overfitting

Retrieval recall@5 falls 0.875 → 0.731; accuracy follows it down 0.850 → 0.702.
The natural suspicion is that dev was overfitted. It was not, and the repo can
show why: **BM25 has no tuned parameters.** M2 measured dense and hybrid
retrieval against it and both lost, so the shipped retriever is the untuned
baseline. There is nothing in the retrieval path that *could* have been fitted
to dev.

The two guardrail thresholds that were fitted on dev (G4's similarity floor,
G5's overlap minimum) act only on abstention, and abstention recall is the one
target that held on test (0.96). So the gap is item difficulty, not leakage.

Where it concentrates:

| qtype | dev recall@5 | test recall@5 |
|---|---|---|
| factual | 0.850 | 0.771 |
| multi | 1.000 | 0.800 |
| table | 0.857 | **0.636** |

Table-lookup questions carry the loss. recall@1 on test is 0.463 — for more
than half of test items the correct chunk is not the top hit. That is the
single highest-leverage thing to fix, and it is a *retrieval* problem, not a
generation or guardrail problem.

## Why false-abstain is the binding constraint

At 20.9% against a 5% target, this is the worst miss. It is also partly
mismeasured in the system's favour — and against it.

On dev, of 5 false abstentions, **2 were retrieval misses**: the gold chunk was
never retrieved, so the model could not have answered, and abstaining was the
correct behaviour. The metric counts those as failures because it cannot
distinguish "refused despite having the evidence" from "refused because the
evidence was absent". Given test recall@5 is 0.731, roughly 27% of test items
have no gold chunk retrieved at all, and abstention on those is right.

This is worth stating plainly rather than using as an excuse: the system's
false-abstain number is inflated by a retrieval weakness, and the fix is better
retrieval, not a looser guardrail. Loosening the guardrail to hit the target
would trade correct refusals for confident wrong answers — the exact failure
this project exists to prevent.

## What the guardrails contributed

Nothing, on this corpus, and the audit trail is in `eval/audit_g3.md`:

- Hallucinated-number rate with enforcement **off**: 0/35 on dev over 56
  emitted figures. The generator did not fabricate.
- G3's cost before it was debugged: 13 of 40 correct answers blocked, judged
  accuracy 0.500, false abstention 47.5%.

The guardrail's measured effect went from **negative** to **zero**. It stays in
because it makes the 0% checkable at zero per-call cost — assurance, not defect
reduction. Claiming it "cut hallucinations" would be false here.

## Honest summary

A system that answers 70% of held-out financial questions correctly, abstains
on 96% of unanswerable ones, and never fabricated a figure — but which misses
its own accuracy, citation and retrieval targets, and abstains four times more
often than intended, mostly because retrieval fails to surface the right table
row.

The failure is legible and localised. That is the deliverable.

## Reproduce

    make eval-retrieval                                   # deterministic tier, $0
    python -m finrag.eval.ablate --split dev              # A4, cached
    PEEK=yes make eval-judged SPLIT=test BASELINE=rag     # consumes a peek
