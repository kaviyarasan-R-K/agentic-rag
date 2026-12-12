import json
import threading
from contextlib import contextmanager

import numpy as np

from ..models import clean_groups
from .base import SqlStore, _acl_clause, acl_list
from .schema import postgres_statements


def qmark_to_format(sql: str) -> str:
    """SQLite style '?' -> psycopg style '%s'. A literal '%' is doubled. Our SQL never has '?' inside quotes."""
    return sql.replace("%", "%%").replace("?", "%s")


def vec_to_text(vec) -> str:
    return "[" + ",".join(f"{float(x):.7g}" for x in np.asarray(vec, dtype=np.float32)) + "]"


def text_to_vec(text: str):
    return np.asarray(json.loads(text), dtype=np.float32) if text is not None else None


class PgStore(SqlStore):
    dialect = "postgres"
    emb_insert = "?::vector"
    emb_select = "embedding::text AS embedding"

    def __init__(self, url: str, pool_max: int = 5, dim: int = 768):
        super().__init__()
        self.dim = dim
        from psycopg.rows import dict_row                # lazy imports: only needed when this backend is used
        from psycopg_pool import ConnectionPool

        if "sslmode=" not in url:
            url += ("&" if "?" in url else "?") + "sslmode=require"
        self._pool = ConnectionPool(url, min_size=1, max_size=pool_max, open=True, timeout=15,
                                    kwargs={"prepare_threshold": None, "row_factory": dict_row})
        self._local = threading.local()

    def _enc(self, vec):
        arr = np.asarray(vec, dtype=np.float32)
        if arr.shape != (self.dim,):
            raise ValueError(f"embedding has {arr.shape} values but the store expects {self.dim}")
        return vec_to_text(arr)

    def _dec(self, raw):
        return text_to_vec(raw)

    def init_schema(self) -> None:
        for statement in postgres_statements(self.dim):
            self._exec(statement)

    def _current(self):
        return getattr(self._local, "conn", None)

    def _exec(self, sql, params=()):
        conn = self._current()
        if conn is not None:
            return conn.execute(qmark_to_format(sql), params).rowcount
        with self._pool.connection() as c:               # commits on a clean exit
            return c.execute(qmark_to_format(sql), params).rowcount

    def _all(self, sql, params=()):
        conn = self._current()
        if conn is not None:
            return list(conn.execute(qmark_to_format(sql), params).fetchall())
        with self._pool.connection() as c:
            return list(c.execute(qmark_to_format(sql), params).fetchall())

    @contextmanager
    def tx(self):
        if self._current() is not None:
            yield
            return
        with self._pool.connection() as conn:            # commit on success, rollback on exception
            self._local.conn = conn
            try:
                yield
            finally:
                self._local.conn = None

    def vector_search(self, tenant_id, groups, qvec, k, model):
        """Nearest chunks by cosine distance using the HNSW index. The access filter is part of the same query.
        Caveat: an ANN index applies filters AFTER finding neighbours, so a very selective filter can return fewer than
        k rows; we over-fetch (k is the candidate pool, e.g. 20) and the build guide explains pgvector's iterative scans."""
        clause, params = _acl_clause(clean_groups(groups))
        qtext = vec_to_text(qvec)
        rows = self._all(
            "SELECT id, document_id, source, title, ord, heading, text, is_public, acl, "
            "1 - (embedding <=> ?::vector) AS score FROM chunks "
            f"WHERE tenant_id = ? AND embedding IS NOT NULL AND embedding_model = ? AND {clause} "
            "ORDER BY embedding <=> ?::vector LIMIT ?",
            (qtext, tenant_id, model, *params, qtext, k))
        out = []
        for r in rows:
            score = float(r.pop("score"))
            r["groups"] = acl_list(r.pop("acl"))
            out.append((r, score))
        return out

    def close(self):
        self._pool.close()