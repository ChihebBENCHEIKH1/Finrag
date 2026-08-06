"""The test-set peek gate: refusal without PEEK=yes, logging, budget exhaustion."""

import pytest

from finrag.eval.report import load_peeks, record_peek
from finrag.eval.score import main as score_main


def test_retrieval_tier_refuses_test_split(capsys):
    rc = score_main(["--tier", "retrieval", "--split", "test"])
    assert rc == 2
    assert "REFUSED" in capsys.readouterr().err


def test_judged_test_refuses_without_peek(monkeypatch, capsys):
    monkeypatch.delenv("PEEK", raising=False)
    rc = score_main(["--tier", "judged", "--split", "test"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "PEEK=yes" in err


def test_record_peek_logs_and_exhausts(tmp_path):
    path = tmp_path / "peeks.json"
    for i in range(3):
        peeks = record_peek(f"reason {i}", "test", path=path)
        assert peeks["count"] == i + 1
    with pytest.raises(RuntimeError, match="budget exhausted"):
        record_peek("one too many", "test", path=path)
    saved = load_peeks(path)
    assert saved["count"] == 3
    assert [e["n"] for e in saved["entries"]] == [1, 2, 3]
    assert all(e["ts"] and e["purpose"] for e in saved["entries"])
