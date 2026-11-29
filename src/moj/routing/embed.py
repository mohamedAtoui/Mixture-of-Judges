"""Prompt embeddings with a disk cache and swappable backends.

Backends:
- `sentence-transformers`: the real thing (all-MiniLM-L6-v2 by default). Needs
  torch >= 2.4, so it runs on Linux/Modal and Apple Silicon.
- `hashing`: torch-free TF-IDF-style hashing vectorizer from scikit-learn. Used
  for unit tests and for local dev on machines where torch has no wheels. Good
  enough to exercise the pipeline, NOT for reported results.

Embeddings are cached to disk keyed by (backend, model, text), so the expensive
pass can run once on Modal and everything downstream works locally off the cache.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from moj.config import ARTIFACTS_DIR

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_PATH = ARTIFACTS_DIR / "embeddings"


class Embedder:
    """Embeds text, memoizing per-text vectors on disk."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        backend: str = "sentence-transformers",
        cache_dir: Path | None = None,
        n_features: int = 384,
    ):
        self.model = model
        self.backend = backend
        self.n_features = n_features
        self.cache_dir = cache_dir or CACHE_PATH
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._impl = None
        self._mem: dict[str, np.ndarray] = {}

    # ---------- cache ----------

    def _cache_file(self) -> Path:
        tag = f"{self.backend}__{self.model.replace('/', '_')}"
        return self.cache_dir / f"{tag}.npz"

    def _load_cache(self) -> None:
        if self._mem:
            return
        path = self._cache_file()
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                keys = json.loads(str(z["keys"].item()))
                vecs = z["vecs"]
            self._mem = {k: vecs[i] for i, k in enumerate(keys)}

    def save_cache(self) -> None:
        if not self._mem:
            return
        keys = list(self._mem)
        vecs = np.stack([self._mem[k] for k in keys])
        np.savez_compressed(self._cache_file(), keys=np.array(json.dumps(keys)), vecs=vecs)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:32]

    # ---------- backends ----------

    def _encode_st(self, texts: list[str]) -> np.ndarray:
        if self._impl is None:
            from sentence_transformers import SentenceTransformer

            self._impl = SentenceTransformer(self.model)
        return np.asarray(
            self._impl.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def _encode_hashing(self, texts: list[str]) -> np.ndarray:
        if self._impl is None:
            from sklearn.feature_extraction.text import HashingVectorizer

            self._impl = HashingVectorizer(
                n_features=self.n_features, alternate_sign=False, norm="l2"
            )
        return np.asarray(self._impl.transform(texts).todense(), dtype=np.float32)

    # ---------- api ----------

    def encode(self, texts: list[str]) -> np.ndarray:
        self._load_cache()
        missing = [t for t in texts if self._key(t) not in self._mem]
        if missing:
            uniq = list(dict.fromkeys(missing))
            fn = self._encode_st if self.backend == "sentence-transformers" else self._encode_hashing
            for text, vec in zip(uniq, fn(uniq)):
                self._mem[self._key(text)] = vec
            self.save_cache()
        return np.stack([self._mem[self._key(t)] for t in texts])
