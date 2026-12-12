import os
import sqlite3
import threading
from contextlib import contextmanager

import numpy as np

from .base import SqlStore


class SqliteStore(SqlStore):
    dialect = "sqlite"

    def __init__(self, path: str = ":memory:", dim: int = 768):
        super().__init__()
        self.dim = dim
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA busy_timeout = 5000")
        self._lock = threading.RLock()
        self._depth = 0

    def _enc(self, vec):
        arr = np.asarray(vec, dtype=np.float32)
        if arr.shape != (self.dim,):
            raise ValueError(f"embedding has {arr.shape} values but the store expects {self.dim}")
        return arr.tobytes()

    def _dec(self, raw):
        return np.frombuffer(raw, dtype=np.float32).copy() if raw is not None else None

    def _exec(self, sql, params=()):
        with self._lock:
            return self._conn.execute(sql, params).rowcount

    def _all(self, sql, params=()):
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    @contextmanager
    def tx(self):
        with self._lock:
            outer = self._depth == 0
            if outer:
                self._conn.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield
            except BaseException:
                self._depth -= 1
                if outer:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                self._depth -= 1
                if outer:
                    self._conn.execute("COMMIT")

    def close(self):
        with self._lock:
            self._conn.close()
