import hashlib
import math
import threading
import time
import zlib
from collections import Counter, OrderedDict

import numpy as np

from .textutil import tokenize


class EmbeddingError(Exception):
    pass


def _unit(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 768):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _slot(self, feature: str):
        h = zlib.crc32(feature.encode())
        sign = 1.0 if zlib.crc32(b"s:" + feature.encode()) & 1 else -1.0
        return h % self.dim, sign

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            for counts, weight in ((Counter(toks), 1.0), (Counter(f"{a}_{b}" for a, b in zip(toks, toks[1:])), 0.5)):
                for feat, count in counts.items():
                    idx, sign = self._slot(feat)
                    out[row, idx] += sign * weight * (1.0 + math.log(count))
        return _unit(out)


class GeminiEmbedder:
    """UNVERIFIED API. Free tier limits are low: batches are small and rate-limit errors are retried with backoff."""

    def __init__(self, model: str = "gemini-embedding-001", dim: int = 768, batch: int = 50, retries: int = 4,
                 sleep=time.sleep):
        from google import genai  # lazy import: only needed for this embedder
        from google.genai import types

        self._client, self._types = genai.Client(), types      # reads GEMINI_API_KEY from the environment
        self.model, self.dim, self.batch, self.retries, self._sleep = model, dim, batch, retries, sleep
        self.name = f"{model}-{dim}"

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        task = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
        vectors = []
        for i in range(0, len(texts), self.batch):
            part = texts[i:i + self.batch]
            for attempt in range(self.retries + 1):
                try:
                    resp = self._client.models.embed_content(
                        model=self.model, contents=part,
                        config=self._types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim))
                    vectors += [list(e.values) for e in resp.embeddings]
                    break
                except Exception as exc:                        # noqa: BLE001
                    if attempt == self.retries:
                        raise EmbeddingError(f"gemini embedding failed: {exc}") from exc
                    self._sleep(2 ** attempt)
        # vectors shorter than the model's native size are not normalised by the API: do it ourselves
        return _unit(np.asarray(vectors, dtype=np.float32))


class SentenceTransformerEmbedder:
    """UNVERIFIED API. `path` is a hub id or a folder, e.g. the model produced by finetune/train_embedder.py."""

    def __init__(self, path: str):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self._model = SentenceTransformer(path)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = "st-" + hashlib.sha256(path.encode()).hexdigest()[:8] + f"-{self.dim}"

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)


class CachedEmbedder:
    def __init__(self, inner, max_entries: int = 2048):
        self.inner, self.max_entries = inner, max_entries
        self.dim, self.name = inner.dim, inner.name
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        keys = [kind + "\x1f" + t for t in texts]
        with self._lock:
            have = {k: self._data[k] for k in keys if k in self._data}
            for k in have:
                self._data.move_to_end(k)
        todo = [(i, t) for i, (k, t) in enumerate(zip(keys, texts)) if k not in have]
        self.hits += len(texts) - len(todo)
        self.misses += len(todo)
        fresh = self.inner.embed([t for _, t in todo], kind) if todo else np.zeros((0, self.dim), dtype=np.float32)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        result = dict(have)                      # build the answer from what we hold NOW, so eviction cannot lose a row
        with self._lock:
            for (i, _), vec in zip(todo, fresh):
                result[keys[i]] = vec
                self._data[keys[i]] = vec
                while len(self._data) > self.max_entries:
                    self._data.popitem(last=False)
        return np.stack([result[k] for k in keys])


def make_embedder(settings):
    """Build the embedder named in the settings and check its size matches the database column."""
    if settings.embedding_provider == "hashing":
        emb = HashingEmbedder(settings.embedding_dim)
    elif settings.embedding_provider == "gemini":
        emb = GeminiEmbedder(settings.embedding_model, settings.embedding_dim)
    else:
        emb = SentenceTransformerEmbedder(settings.local_embedding_path)
    if emb.dim != settings.embedding_dim:
        raise EmbeddingError(f"the embedder makes {emb.dim}-dimensional vectors but ERAG_EMBEDDING_DIM is "
                             f"{settings.embedding_dim}: set ERAG_EMBEDDING_DIM={emb.dim} (and use a fresh database "
                             "or migrate the vector column)")
    return CachedEmbedder(emb)
