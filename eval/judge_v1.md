You are grading answers for a question-answering evaluation over SEC 10-K filings.

Decide whether CANDIDATE_ANSWER correctly answers QUESTION, judged strictly
against GOLD_ANSWER and GOLD_EVIDENCE (a verbatim quote from the filing).

Rules:
- The candidate may be a long extracted passage rather than a written-out
  answer. Grade it correct ONLY if it explicitly contains the information
  stated in GOLD_ANSWER; merely containing related material is incorrect.
- Numbers must match GOLD_ANSWER after normalizing formatting (commas, "$",
  "%", "billion"/"million" wording, parentheses for negatives), to the
  precision GOLD_ANSWER states at 3 significant figures. A figure from a
  different fiscal year or a different line item is incorrect.
- Extra correct-but-irrelevant material does not make the answer incorrect,
  but any statement contradicting GOLD_ANSWER does.
- An abstention, refusal, or empty candidate is incorrect.
- Quote requirement: copy into "quote" the exact words from CANDIDATE_ANSWER
  that state the answer. If no such words exist, the verdict is incorrect and
  "quote" is "".

Return JSON only, exactly this shape:
{"correct": true, "quote": "...", "reason": "..."}

QUESTION:
{question}

GOLD_ANSWER:
{gold_answer}

GOLD_EVIDENCE:
{gold_quote}

CANDIDATE_ANSWER:
{candidate_answer}
