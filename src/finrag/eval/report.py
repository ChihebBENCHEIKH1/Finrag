"""Run reports and the test-set peek counter.

eval/report.json is the latest report; results/run_*.json is append-only
history. results/peeks.json is the logged test-peek counter: judged test runs
are the ONLY code path that increments it, and `score.py` refuses to start one
without PEEK=yes. Budget: 3 peeks, pre-registered in eval/protocol.md.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2].parent
REPORT_PATH = ROOT / "eval" / "report.json"
PEEKS_PATH = ROOT / "results" / "peeks.json"
RUNS_DIR = ROOT / "results"

PEEK_BUDGET = 3


def git_sha(root: Path = ROOT) -> str:
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def config_hash(root: Path = ROOT) -> str:
    h = hashlib.sha256()
    for rel in ["configs/corpus.yaml", "eval/evalset.jsonl", "eval/judge_v1.md"]:
        p = root / rel
        if p.exists():
            h.update(rel.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def load_peeks(path: Path = PEEKS_PATH) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"count": 0, "budget": PEEK_BUDGET, "entries": []}


def record_peek(purpose: str, split: str, path: Path = PEEKS_PATH, root: Path = ROOT) -> dict:
    """Increment the peek counter. Raises once the budget would be exceeded."""
    peeks = load_peeks(path)
    if peeks["count"] >= peeks["budget"]:
        raise RuntimeError(
            f"peek budget exhausted ({peeks['count']}/{peeks['budget']}); "
            "eval/protocol.md pre-registers exactly 3 judged test evaluations"
        )
    peeks["count"] += 1
    peeks["entries"].append(
        {
            "n": peeks["count"],
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_sha": git_sha(root),
            "split": split,
            "purpose": purpose,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(peeks, indent=1))
    return peeks


def write_report(payload: dict, root: Path = ROOT) -> Path:
    payload = dict(payload)
    payload["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["git_sha"] = git_sha(root)
    payload["config_hash"] = config_hash(root)
    payload["peeks"] = load_peeks(root / "results" / "peeks.json")
    report_path = root / "eval" / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    run_name = f"run_{payload['ts'].replace(':', '').replace('-', '')[:15]}_{payload['git_sha']}_{payload.get('tier', 'x')}_{payload.get('split', 'x')}.json"
    run_path = root / "results" / run_name
    run_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    return report_path
