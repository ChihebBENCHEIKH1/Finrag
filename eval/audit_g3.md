# G3 audit — is the zero hallucination rate real?

The A4 ablation reports a hallucinated-number rate of **0.000 with guardrails
off** on dev. A zero is exactly the kind of number that is usually an artifact,
so this is the check that it is not.

## Is the metric vacuous?

No. Over the 35 dev answerable items the model answered with guardrails off:

| | |
|---|---|
| answers containing ≥1 figure | 25 / 35 (71%) |
| total figures emitted | 56 |

The model is emitting financial figures at volume. A zero rate over 56 figures
is a measurement, not an empty set.

## Strict vs lenient grounding

Grounding is checked at 3 significant figures, and G3 accepts a figure if
**either** its scaled or its bare reading appears in the cited text. That
leniency exists because 10-K tables declare units in a column header — the cell
reads `11,205` while the correct answer reads `$11,205 million`, so the scaled
value appears nowhere.

The leniency is load-bearing, and it is the entire difference between the two
possible headline numbers:

| Audit | Ungrounded answers |
|---|---|
| strict (scaled reading only) | 8 / 35 = **22.9%** |
| lenient (either reading) | 0 / 35 = **0.0%** |

A rule that moves the headline from 23% to 0% has to be justified, not assumed.
It could equally be hiding genuine scale errors — a model writing "$11,205
million" where the filing means thousands would pass.

## Hand-check of all 8 strict-flagged cases

Every one was inspected against its cited chunk text:

| qid | figure in answer | bare value in cited text | chunk declares units |
|---|---|---|---|
| a-0021 | $11,205 million | yes | no (value appears verbatim) |
| a-0038 | 2.3 million shares | yes | yes |
| a-0040 | £942 million | yes | yes |
| a-0042 | $82 million | yes | yes |
| a-0087 | $24,608 million | yes | yes |
| a-0089 | $170,794 million | yes | yes |
| a-0103 | 24,359 million shares | yes | yes |
| a-0107 | $1,439 million | yes | yes |

**8 of 8 are legitimate.** Seven sit in chunks that explicitly state "in
millions"; the eighth has its value verbatim in the cited text. None is a scale
error. The leniency rule is correct on this corpus, and the strict 22.9% is an
artifact of not modelling how financial tables express units.

**Conclusion: the 0.0% hallucinated-number rate is real.**

## What that means for the guardrails

It means G3 did not earn its keep here, and the honest reading is worse than
neutral:

- **What it caught:** nothing. `gemini-2.5-flash-lite`, given 5 relevant chunks
  and instructed to quote figures as filed, did not fabricate a single figure
  across 56 emitted.
- **What it cost:** before the fixes in `a051405`, G3 blocked 13 of 40 correct
  answers (32.5%), driving judged accuracy down to 0.500 and false abstention
  to 47.5%.

So on this corpus the guardrail's measured effect was **negative** until it was
debugged, and **zero** afterwards. That is not the result the plan predicted,
and it is reported because it is what the measurement says.

Two things it does not license concluding. It is not evidence that grounding
guardrails are unnecessary in general — a weaker generator, a longer answer
budget, a corpus with more derivable quantities, or a prompt that did not
forbid derived figures would each move this. And the guardrail still carries
real option value: it is the component that makes the 0% *checkable* rather
than asserted, and it runs at zero cost per call in production. But it earns
its place here as an assurance mechanism, not as a defect-reduction one, and
saying otherwise would be selling a number the data does not support.

Reproduce: `python -m finrag.eval.ablate --split dev`
