"""Dense embeddings for the hybrid retriever (M2).

BGE-small-en-v1.5: 384-d, CLS-pooled, L2-normalised, so cosine similarity is a
plain inner product. The model is pinned by commit SHA rather than by tag —
a moved tag would silently change every number in eval/report.json.

BGE is asymmetric by design: queries carry a task instruction prefix and
passages do not. Dropping the prefix is a real recall regression rather than a
stylistic choice, so QUERY_PREFIX is applied in exactly one place and its
effect is ablated in the M2 results rather than assumed.

Embeddings are cached on disk keyed by (model, revision, pooling, prefix,
sha256 of the exact input texts). Any change to the corpus or the model
invalidates the cache by construction, so a stale cache cannot survive a
re-chunk and quietly serve embeddings for text that no longer exists.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
POOLING = "cls"
MAX_TOKENS = 512
DIM = 384

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "results" / "embcache"


def _fingerprint(texts: list[str], *, is_query: bool) -> str:
    h = hashlib.sha256()
    for part in (MODEL_ID, MODEL_REVISION, POOLING, str(MAX_TOKENS),
                 QUERY_PREFIX if is_query else "", str(is_query)):
        h.update(part.encode())
        h.update(b"\x00")
    for t in texts:
        h.update(t.encode())
        h.update(b"\x00")
    return h.hexdigest()


class Embedder:
    """Loads the model lazily — importing this module must stay cheap for tests."""

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tok = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self._model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self._model.eval().to(self.device)

    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool,
        batch_size: int = 32,
        use_cache: bool = True,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)

        fp = _fingerprint(texts, is_query=is_query)
        cache_path = CACHE_DIR / f"{fp}.npy"
        if use_cache and cache_path.exists():
            return np.load(cache_path)

        self._load()
        prepared = [QUERY_PREFIX + t for t in texts] if is_query else list(texts)
        out = np.empty((len(prepared), DIM), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(prepared), batch_size):
                batch = self._tok(
                    prepared[i : i + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                ).to(self.device)
                # CLS pooling, then L2-normalise so cosine == dot product.
                vec = self._model(**batch).last_hidden_state[:, 0]
                vec = torch.nn.functional.normalize(vec, p=2, dim=1)
                out[i : i + batch_size] = vec.float().cpu().numpy()

        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, out)
            (CACHE_DIR / f"{fp}.json").write_text(
                json.dumps(
                    {
                        "model_id": MODEL_ID,
                        "revision": MODEL_REVISION,
                        "pooling": POOLING,
                        "max_tokens": MAX_TOKENS,
                        "is_query": is_query,
                        "query_prefix": QUERY_PREFIX if is_query else None,
                        "n": len(texts),
                        "dim": DIM,
                        "device": self.device,
                        "dtype": "float32",
                    },
                    indent=2,
                )
                + "\n"
            )
        return out


_SHARED: Embedder | None = None


def shared() -> Embedder:
    """One model instance per process — loading it per retriever is wasteful."""
    global _SHARED
    if _SHARED is None:
        _SHARED = Embedder(device=os.environ.get("FINRAG_DEVICE"))
    return _SHARED
