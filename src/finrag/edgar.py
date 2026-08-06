"""SEC EDGAR client: locate and download the latest 10-K per issuer.

EDGAR fair-access policy requires a descriptive User-Agent with a contact
address and asks for <= 10 requests/second; we send one identifying UA and
sleep between requests.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests

USER_AGENT = "Chiheb Bencheikh bencheikh.chiheb@gmail.com"
_HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}
_SLEEP_S = 0.5

# Issuers are fixed by the plan: 5 mega-cap non-banks (banks excluded — a bank
# 10-K alone runs 300+ pages and nothing in this eval needs one).
ISSUERS: dict[str, str] = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
    "COST": "0000909832",
    "ADBE": "0000796343",
}

_IMG_RE = re.compile(r"""src=["']([^"']+\.(?:jpg|jpeg|gif|png))["']""", re.IGNORECASE)


@dataclass
class Filing:
    ticker: str
    cik: str
    accession: str  # with dashes, e.g. 0000320193-25-000123
    form: str
    filing_date: str
    report_date: str
    primary_document: str
    source_url: str
    html_path: Path
    html_sha256: str


def _get(url: str, session: requests.Session) -> requests.Response:
    time.sleep(_SLEEP_S)
    resp = session.get(url, headers=_HEADERS, timeout=60)
    resp.raise_for_status()
    return resp


def latest_10k_meta(ticker: str, session: requests.Session) -> dict:
    """Return metadata of the most recent original 10-K (amendments excluded)."""
    cik = ISSUERS[ticker]
    subs = _get(f"https://data.sec.gov/submissions/CIK{cik}.json", session).json()
    recent = subs["filings"]["recent"]
    candidates = [
        {
            "accession": recent["accessionNumber"][i],
            "form": recent["form"][i],
            "filing_date": recent["filingDate"][i],
            "report_date": recent["reportDate"][i],
            "primary_document": recent["primaryDocument"][i],
        }
        for i in range(len(recent["form"]))
        if recent["form"][i] == "10-K"
    ]
    if not candidates:
        raise RuntimeError(f"no 10-K found in recent filings for {ticker}")
    return max(candidates, key=lambda c: c["filing_date"])


def download_10k(ticker: str, raw_dir: Path, session: requests.Session) -> Filing:
    """Download the primary 10-K document plus any referenced image assets."""
    cik = ISSUERS[ticker]
    meta = latest_10k_meta(ticker, session)
    acc_nodash = meta["accession"].replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}"
    url = f"{base}/{meta['primary_document']}"

    doc_dir = raw_dir / ticker
    doc_dir.mkdir(parents=True, exist_ok=True)
    html_path = doc_dir / meta["primary_document"]
    if not html_path.exists():
        html_path.write_bytes(_get(url, session).content)

    html = html_path.read_text(errors="replace")
    for img in sorted(set(_IMG_RE.findall(html))):
        if "/" in img:  # only same-directory assets
            continue
        img_path = doc_dir / img
        if not img_path.exists():
            try:
                img_path.write_bytes(_get(f"{base}/{img}", session).content)
            except requests.HTTPError:
                pass  # missing figure asset only affects rendering cosmetics

    return Filing(
        ticker=ticker,
        cik=cik,
        accession=meta["accession"],
        form=meta["form"],
        filing_date=meta["filing_date"],
        report_date=meta["report_date"],
        primary_document=meta["primary_document"],
        source_url=url,
        html_path=html_path,
        html_sha256=hashlib.sha256(html_path.read_bytes()).hexdigest(),
    )
