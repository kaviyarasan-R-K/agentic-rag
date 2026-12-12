import hashlib
import json
import threading
import time
from collections import OrderedDict

import numpy as np

from .textutil import tokenize


def normalize_question(question: str) -> str:
    return " ".join(tokenize(question))


def cache_key(tenant_id: str, groups_key: str, question: str, corpus_version: str, route: str, prompt_version: str) -> str:
    raw = "\x1f".join([tenant_id, groups_key, normalize_question(question), corpus_version, route, prompt_version])
    return hashlib.sha256(raw.encode()).hexdigest()


class MemoryCache:
    """In-process LRU with expiry. ttl <= 0 disables it."""

    def __init__(self, ttl_seconds: float, max_entries: int = 1000, clock=time.time):
        self.ttl, self.max_entries, self.clock = ttl_seconds, max_entries, clock
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: str):
        with self._lock:
            item = self._data.get(key)
            if item is None or item[0] < self.clock():
                self._data.pop(key, None)
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return item[1]

    def put(self, key: str, value: dict) -> None:
        if self.ttl <= 0:
            return
        with self._lock:
            self._data[key] = (self.clock() + self.ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self):
        return len(self._data)


class RedisCache:
    """Same interface, shared between several API processes (Render Key Value). UNVERIFIED API (redis-py, from the docs)."""

    def __init__(self, url: str, ttl_seconds: int):
        import redis  # lazy import

        self._r = redis.Redis.from_url(url)
        self.ttl = ttl_seconds
        self.hits = self.misses = 0

    def get(self, key: str):
        raw = self._r.get("erag:" + key)
        if raw is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(raw)

    def put(self, key: str, value: dict) -> None:
        if self.ttl > 0:
            self._r.setex("erag:" + key, int(self.ttl), json.dumps(value))


class SemanticCache:
    """Nearest-question lookup. Entries are scoped to (tenant, groups, corpus version, route, prompt version) by a scope key."""

    def __init__(self, ttl_seconds: float, threshold: float = 0.93, min_overlap: float = 0.6, max_entries: int = 500,
                 clock=time.time):
        self.ttl, self.threshold, self.min_overlap, self.max_entries, self.clock = (
            ttl_seconds, threshold, min_overlap, max_entries, clock)
        self._entries: dict = {}
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def scope(tenant_id, groups_key, corpus_version, route, prompt_version) -> str:
        return "\x1f".join([tenant_id, groups_key, corpus_version, route, prompt_version])

    def get(self, scope: str, question: str, qvec):
        words = set(tokenize(question))
        with self._lock:
            entries = [e for e in self._entries.get(scope, []) if e["expires"] >= self.clock()]
            self._entries[scope] = entries
        best, best_sim = None, 0.0
        for e in entries:
            sim = float(np.dot(e["vec"], qvec))
            union = len(words | e["words"]) or 1
            overlap = len(words & e["words"]) / union
            if sim >= self.threshold and overlap >= self.min_overlap and sim > best_sim:
                best, best_sim = e, sim
        if best is None:
            self.misses += 1
            return None
        self.hits += 1
        return best["value"]

    def put(self, scope: str, question: str, qvec, value: dict) -> None:
        if self.ttl <= 0:
            return
        with self._lock:
            entries = self._entries.setdefault(scope, [])
            entries.append({"vec": np.asarray(qvec, dtype=np.float32), "words": set(tokenize(question)),
                            "value": value, "expires": self.clock() + self.ttl})
            del entries[:-self.max_entries]
