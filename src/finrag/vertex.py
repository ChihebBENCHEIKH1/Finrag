"""Minimal Vertex AI client: ADC token auth, global endpoint, cost metering.

- Auth is a short-lived ADC access token from `gcloud auth print-access-token`
  (no API keys are ever created).
- Every successful call appends token usage and list-price cost to
  results/spend.jsonl; callers pass a `purpose` tag so eval/costs.md can be
  reconciled per phase.
- Thinking is disabled by default (budget 0): judge and generation calls are
  scored on their final text only, and thinking tokens bill as output.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
import os
from pathlib import Path

import requests

# Set FINRAG_GCP_PROJECT to your own Vertex project. Only the judged tier and
# eval-set generation call Vertex at all; the deterministic tier, the guardrail
# suite and `make repro` run from the committed cache with no project and no
# network, so the repo is fully reproducible without any GCP account.
PROJECT = os.environ.get("FINRAG_GCP_PROJECT", "")
LOCATION = os.environ.get("FINRAG_GCP_LOCATION", "global")
ENDPOINT = (
    "https://aiplatform.googleapis.com/v1/projects/{project}"
    "/locations/{location}/publishers/google/models/{model}:generateContent"
)

# Vertex list prices, USD per 1M tokens (recorded 2026-08; the basis for every
# cost number in this repo).
PRICES = {
    "gemini-2.5-flash": {"in": 0.30, "out": 2.50},
    "gemini-2.5-flash-lite": {"in": 0.10, "out": 0.40},
    "gemini-2.5-pro": {"in": 1.25, "out": 10.00},
}

ROOT = Path(__file__).resolve().parents[2]
SPEND_LOG = ROOT / "results" / "spend.jsonl"

_token: dict = {"value": None, "ts": 0.0}
_RETRYABLE = {429, 500, 502, 503, 504}


def _access_token() -> str:
    if _token["value"] is None or time.time() - _token["ts"] > 45 * 60:
        out = subprocess.run(
            ["gcloud", "auth", "print-access-token"],
            capture_output=True, text=True, check=True, timeout=60,
        )
        _token["value"] = out.stdout.strip()
        _token["ts"] = time.time()
    return _token["value"]


def cost_usd(model: str, tok_in: int, tok_out: int) -> float:
    p = PRICES[model]
    return tok_in / 1e6 * p["in"] + tok_out / 1e6 * p["out"]


def _log_spend(model: str, tok_in: int, tok_out: int, purpose: str) -> None:
    SPEND_LOG.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "tok_in": tok_in,
        "tok_out": tok_out,
        "cost_usd": round(cost_usd(model, tok_in, tok_out), 6),
        "purpose": purpose,
    }
    with SPEND_LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def total_spend() -> float:
    if not SPEND_LOG.exists():
        return 0.0
    return sum(json.loads(l)["cost_usd"] for l in SPEND_LOG.read_text().splitlines() if l)


class VertexClient:
    """generateContent with retries; returns (text, usage dict)."""

    def __init__(self, model: str):
        if model not in PRICES:
            raise ValueError(f"model {model} not in the allowed/priced set")
        self.model = model

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        response_json: bool = False,
        thinking_budget: int = 0,
        purpose: str = "unspecified",
    ) -> tuple[str, dict]:
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "seed": 17,
                "thinkingConfig": {"thinkingBudget": thinking_budget},
            },
        }
        if response_json:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if not PROJECT:
            raise SystemExit(
                "FINRAG_GCP_PROJECT is unset. Only the judged tier needs it; the "
                "deterministic tier and `make repro` run from the committed cache."
            )
        url = ENDPOINT.format(project=PROJECT, location=LOCATION, model=self.model)

        last_err = None
        for attempt in range(5):
            resp = requests.post(
                url,
                headers={
                    "Authorization": f"Bearer {_access_token()}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=180,
            )
            if resp.status_code in _RETRYABLE:
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            data = resp.json()
            try:
                text = data["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError) as e:
                raise RuntimeError(f"unexpected response shape: {json.dumps(data)[:500]}") from e
            um = data.get("usageMetadata", {})
            usage = {
                "tok_in": um.get("promptTokenCount", 0),
                "tok_out": um.get("candidatesTokenCount", 0)
                + um.get("thoughtsTokenCount", 0),
                "model_version": data.get("modelVersion", self.model),
            }
            _log_spend(self.model, usage["tok_in"], usage["tok_out"], purpose)
            return text, usage
        raise RuntimeError(f"vertex call failed after retries: {last_err}")
