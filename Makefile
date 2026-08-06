SHELL := /bin/bash
PY := .venv/bin/python
SEED := 17
SPLIT ?= dev
PEEK ?= no
K ?= 5

.PHONY: setup ingest-full chunk verify-ingest test eval-retrieval eval-judged \
        gen-evalset audit-sample baseline-judged index repro

setup:
	uv sync --frozen

# ---- M0: corpus ------------------------------------------------------------
# Download 5 EDGAR 10-K filings, print to PDF, count pages, docling -> markdown,
# chunk. Prints chunk count + corpus sha256. Outputs: data/raw (ignored),
# data/corpus_md/ + data/chunks.jsonl (committed), configs/corpus.yaml.
ingest-full:
	$(PY) -m finrag.ingest --all

chunk:
	$(PY) -m finrag.chunk

verify-ingest:
	$(PY) -m finrag.ingest --verify

# ---- M1: eval --------------------------------------------------------------
test:
	.venv/bin/pytest

gen-evalset:
	$(PY) -m finrag.eval.make_evalset --seed $(SEED)

audit-sample:
	$(PY) -m finrag.eval.make_evalset --audit-sample --seed $(SEED)

# Deterministic tier: retrieval metrics on the dev split only ($0, no API).
# Test-split retrieval numbers are only produced inside a logged judged peek.
eval-retrieval:
	$(PY) -m finrag.eval.score --tier retrieval --split dev --baseline bm25 --k $(K)

# Judged tier: SPLIT=test requires PEEK=yes and increments the logged counter.
eval-judged:
	PEEK=$(PEEK) $(PY) -m finrag.eval.score --tier judged --split $(SPLIT) --baseline $(BASELINE)

# ---- later milestones (stubs fail loudly until implemented) ----------------
index:
	@echo "M2 not implemented yet: hybrid index lands after the baseline numbers are committed." && exit 1

repro:
	@echo "M6 not implemented yet." && exit 1
