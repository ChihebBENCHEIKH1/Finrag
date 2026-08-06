"""Prompt-hash LLM response cache, committed to the repo.

Key = sha256 of the canonicalized request (model + prompt + generation params).
Hits are $0 and offline: `make repro` replays every judged number from this
directory without network access. Entries record usage and model version so
historical costs stay auditable.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "results" / "cache"


def request_key(model: str, prompt: str, params: dict) -> str:
    payload = json.dumps(
        {"model": model, "prompt": prompt, "params": params},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def cached_generate(
    model: str,
    prompt: str,
    params: dict,
    call: Callable[[], tuple[str, dict]],
    cache_dir: Path | None = None,
) -> tuple[str, dict, bool]:
    """Return (text, usage, was_hit). `call` runs only on a miss."""
    cdir = cache_dir or CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    key = request_key(model, prompt, params)
    path = cdir / f"{key}.json"
    if path.exists():
        entry = json.loads(path.read_text())
        return entry["response_text"], entry["usage"], True
    text, usage = call()
    entry = {
        "key": key,
        "model": model,
        "params": params,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt": prompt,
        "response_text": text,
        "usage": usage,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(entry, ensure_ascii=False, indent=1))
    return text, usage, False
