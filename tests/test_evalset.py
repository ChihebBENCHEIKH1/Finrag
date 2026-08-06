"""Gold-integrity gates of the eval-set generator: quote location, validation,
seeded stratified split. No network — these are the pure functions."""

from finrag.eval.make_evalset import locate_quote, stratified_split, validate

MD = "Intro text. Net sales were $ 391,035 million in fiscal 2025. Trailer."
CHUNK = {"chunk_id": "X-0001", "doc": "X", "char_start": 12, "char_end": 60}


def test_locate_quote_exact_offsets():
    span = locate_quote("$ 391,035 million", CHUNK, MD)
    assert span is not None
    s, e = span
    assert MD[s:e] == "$ 391,035 million"
    assert CHUNK["char_start"] <= s and e <= CHUNK["char_end"]


def test_locate_quote_rejects_outside_or_absent():
    assert locate_quote("Trailer", CHUNK, MD) is None  # outside the chunk range
    assert locate_quote("$391,035million", CHUNK, MD) is None  # not verbatim
    assert locate_quote("", CHUNK, MD) is None


def _mds():
    return {"X": MD}


def test_validate_accepts_good_item():
    cand = {
        "question": "What were X Corp's net sales in fiscal 2025?",
        "answer": "$391,035 million",
        "quote": "Net sales were $ 391,035 million",
    }
    valid, reason = validate(cand, "factual", [CHUNK], _mds())
    assert reason == "ok"
    assert valid["spans"][0]["doc"] == "X"
    assert MD[valid["spans"][0]["char_start"]:valid["spans"][0]["char_end"]] == cand["quote"]


def test_validate_rejects_banned_reference():
    cand = {"question": "According to the excerpt, what were net sales?",
            "answer": "$391,035 million", "quote": "Net sales were $ 391,035 million"}
    valid, reason = validate(cand, "factual", [CHUNK], _mds())
    assert valid is None and "references" in reason


def test_validate_rejects_unlocatable_quote():
    cand = {"question": "What were X Corp's net sales in fiscal 2025?",
            "answer": "$391,035 million", "quote": "totally absent words"}
    valid, reason = validate(cand, "factual", [CHUNK], _mds())
    assert valid is None and "not found" in reason


def test_validate_rejects_numeric_mismatch():
    cand = {"question": "What were X Corp's net sales in fiscal 2025?",
            "answer": "$999,999 million", "quote": "Net sales were $ 391,035 million"}
    valid, reason = validate(cand, "factual", [CHUNK], _mds())
    assert valid is None and "numeric" in reason


def test_stratified_split_exact_and_deterministic():
    def mk():
        items = []
        for company in "ABCDE":
            for qtype, n in [("factual", 12), ("table", 8), ("multi", 4)]:
                for i in range(n):
                    items.append({"company": company, "qtype": qtype,
                                  "question": f"{company}-{qtype}-{i}"})
        return items

    a, b = mk(), mk()
    stratified_split(a, 40, lambda it: (it["company"], it["qtype"]))
    stratified_split(b, 40, lambda it: (it["company"], it["qtype"]))
    assert sum(it["split"] == "dev" for it in a) == 40
    assert sum(it["split"] == "test" for it in a) == 80
    assert [it["split"] for it in a] == [it["split"] for it in b], "split must be seeded"
    # stratification: every (company, qtype) group contributes to dev
    for company in "ABCDE":
        n_dev = sum(it["split"] == "dev" for it in a if it["company"] == company)
        assert 6 <= n_dev <= 10, f"company {company} dev share skewed: {n_dev}"
