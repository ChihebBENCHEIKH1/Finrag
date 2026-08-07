# M2 — hybrid retrieval: the baseline won

Dev split (40 answerable items), k=5, deterministic tier, $0 API, no test peek.
Pre-registered bar: the M1 BM25 floor. Result: **nothing beat it.**

| System | recall@5 | MRR@10 | precision@5 | recall@1 | vs BM25 |
|---|---|---|---|---|---|
| **bm25** (M1 floor) | **0.875** | **0.7515** | 0.195 | 0.675 | — |
| hybrid (RRF, k=60) | 0.825 | 0.6501 | 0.175 | 0.550 | **−0.050** |
| dense (bge-small) | 0.550 | 0.4623 | 0.115 | 0.350 | −0.325 |
| dense_noprefix | 0.550 | 0.4346 | 0.115 | 0.350 | −0.325 |

## What happened

**Dense retrieval is not competitive on this corpus.** 0.55 vs 0.875 recall@5 is
not a tuning gap, it is a mismatch. Financial questions quote the filing's own
vocabulary — "effective tax rate", "remaining performance obligations",
"deferred revenue" are terms of art with exact string matches in the source.
Lexical search is close to optimal for that, and a 384-d general-purpose
sentence embedding has nothing to add: it maps "how much did they spend on
buybacks" and "what was the repurchase authorisation" near each other, which
is precisely the distinction a 10-K question turns on.

**Fusion made it worse, not better.** RRF is usually pitched as free insurance:
fuse two systems, get the best of both. It is not free. RRF weights by rank
alone, so a chunk the weak system ranks 1st scores `1/61` regardless of the
fact that the weak system is wrong most of the time. Fusing a 0.875 system with
a 0.550 system yields 0.825 — the strong system, damaged. Fusion helps when the
two systems are of comparable strength and fail independently; here the second
condition may hold but the first plainly does not.

**The BGE query prefix affects ranking, not membership.** `dense` and
`dense_noprefix` have identical recall@5 and precision@5 (0.550 / 0.115) but
different MRR@10 (0.4623 vs 0.4346). The prefix reorders the top-10 without
changing which chunks reach it. Worth 6% relative MRR, worth nothing to recall
— exactly the kind of claim that gets asserted from a model card and is here
measured instead.

## Decision

BM25 remains the retriever going into M3. Dense and hybrid stay in the repo,
registered and tested, because the negative result is the finding — deleting
them would leave the reader with "he used BM25" instead of "he tried the
fashionable thing, measured it, and it lost".

Not claimed: that dense retrieval is bad in general, or that hybrid is a bad
technique. The claim is scoped to this corpus, this embedding model, and this
question distribution. A domain-adapted financial embedder, or a corpus with
more paraphrase between question and source, could easily invert this.

## Reproduce

    make eval-retrieval                     # bm25
    python -m finrag.eval.score --tier retrieval --split dev --baseline dense  --k 5
    python -m finrag.eval.score --tier retrieval --split dev --baseline hybrid --k 5

Embeddings: BAAI/bge-small-en-v1.5 @ 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a,
CLS-pooled, L2-normalised, fp32, CPU. Exact inner-product search over 1,679
chunks — see `retrieval.py` for why no ANN index is used at this scale.
