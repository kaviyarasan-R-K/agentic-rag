
import threading
from contextlib import AbstractContextManager

import numpy as np

from ..models import clean_groups
from ..util import jdump, jload, new_id, now
from .schema import tables


def acl_text(groups) -> str:
    """['hr','finance'] -> ',finance,hr,'  (empty list -> '' meaning public)."""
    groups = clean_groups(groups)
    return "," + ",".join(groups) + "," if groups else ""


def acl_list(text: str) -> list[str]:
    return [g for g in (text or "").split(",") if g]


def _acl_clause(groups, alias: str = ""):
    """SQL condition: public rows, or rows whose acl contains one of the caller's groups. Groups were validated to
    [a-z0-9-], so they cannot contain LIKE wildcards."""
    p = alias + "." if alias else ""
    groups = clean_groups(groups)
    parts, params = [f"{p}is_public = 1"], []
    for g in groups:
        parts.append(f"{p}acl LIKE ?")
        params.append(f"%,{g},%")
    return "(" + " OR ".join(parts) + ")", params


class SqlStore:
    dialect = "base"
    emb_insert = "?"                 # SQL fragment used to insert an embedding value
    emb_select = "embedding"         # SQL fragment used to read it back as a column named 'embedding'

    def __init__(self):
        self._vcache: dict = {}
        self._vlock = threading.Lock()
        self.dim = 768

    # -- primitives supplied by subclasses ------------------------------------------------------
    def _exec(self, sql: str, params=()) -> int:
        raise NotImplementedError

    def _all(self, sql: str, params=()) -> list[dict]:
        raise NotImplementedError

    def tx(self) -> AbstractContextManager:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def _enc(self, vec):
        raise NotImplementedError

    def _dec(self, raw):
        raise NotImplementedError

    # -- helpers --------------------------------------------------------------------------------
    def _one(self, sql, params=()):
        rows = self._all(sql, params)
        return rows[0] if rows else None

    def init_schema(self) -> None:
        for stmt in tables(self.dialect, self.dim):
            self._exec(stmt)

    def ping(self) -> bool:
        try:
            return bool(self._all("SELECT 1 AS ok"))
        except Exception:
            return False

    # -- tenants and keys -----------------------------------------------------------------------
    def create_tenant(self, name: str) -> str:
        row = self._one("SELECT id FROM tenants WHERE name = ?", (name,))
        if row:
            return row["id"]
        tid = new_id()
        self._exec("INSERT INTO tenants (id, name, created_at) VALUES (?, ?, ?) ON CONFLICT (name) DO NOTHING",
                   (tid, name, now()))
        return self._one("SELECT id FROM tenants WHERE name = ?", (name,))["id"]

    def get_tenant(self, tenant_id: str):
        return self._one("SELECT * FROM tenants WHERE id = ?", (tenant_id,))

    def add_api_key(self, tenant_id, key_hash, prefix, role, groups, label="") -> str:
        kid = new_id()
        self._exec("INSERT INTO api_keys (id, tenant_id, key_hash, prefix, role, acl, label, created_at) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   (kid, tenant_id, key_hash, prefix, role, acl_text(groups), label, now()))
        return kid

    def find_api_key(self, key_hash: str):
        row = self._one("SELECT id, tenant_id, role, acl, label FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                        (key_hash,))
        if row:
            row["groups"] = acl_list(row.pop("acl"))
        return row

    def list_keys(self, tenant_id: str):
        rows = self._all("SELECT id, prefix, role, acl, label, created_at, revoked_at FROM api_keys "
                         "WHERE tenant_id = ? ORDER BY created_at", (tenant_id,))
        for r in rows:
            r["groups"] = acl_list(r.pop("acl"))
        return rows

    def revoke_api_key(self, tenant_id: str, key_id: str) -> bool:
        return self._exec("UPDATE api_keys SET revoked_at = ? WHERE id = ? AND tenant_id = ? AND revoked_at IS NULL",
                          (now(), key_id, tenant_id)) > 0

    # -- documents and chunks -------------------------------------------------------------------
    def get_document(self, tenant_id: str, source: str):
        row = self._one("SELECT * FROM documents WHERE tenant_id = ? AND source = ?", (tenant_id, source))
        if row:
            row["groups"] = acl_list(row["acl"])
        return row

    def list_documents(self, tenant_id: str, groups=None):
        """groups=None lists every document (admin view of the corpus); a list restricts to what those groups may see."""
        if groups is None:
            rows = self._all("SELECT id, source, title, content_hash, is_public, acl, version, updated_at, "
                             "(SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunks "
                             "FROM documents d WHERE tenant_id = ? ORDER BY source", (tenant_id,))
        else:
            clause, params = _acl_clause(groups, "d")
            rows = self._all("SELECT id, source, title, content_hash, is_public, acl, version, updated_at, "
                             "(SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunks "
                             f"FROM documents d WHERE tenant_id = ? AND {clause} ORDER BY source",
                             (tenant_id, *params))
        for r in rows:
            r["groups"] = acl_list(r.pop("acl"))
        return rows

    def read_document(self, tenant_id: str, groups, source: str):
        """Full text of one document, or None if it does not exist OR the caller may not see it (same answer for both,
        so the response does not reveal that a restricted document exists)."""
        clause, params = _acl_clause(groups)
        return self._one(f"SELECT source, title, text, version FROM documents WHERE tenant_id = ? AND source = ? "
                         f"AND {clause}", (tenant_id, source, *params))

    def chunk_embedding_cache(self, tenant_id: str, document_id: str) -> dict:
        """text_hash -> (embedding_model, vector) for the chunks currently stored, so an edited document only
        re-embeds the chunks whose text actually changed."""
        rows = self._all(f"SELECT text_hash, embedding_model, {self.emb_select} FROM chunks "
                         "WHERE tenant_id = ? AND document_id = ? AND embedding IS NOT NULL", (tenant_id, document_id))
        return {r["text_hash"]: (r["embedding_model"], self._dec(r["embedding"])) for r in rows}

    def upsert_document(self, tenant_id, source, title, text, content_hash, groups, chunks) -> dict:
        """Replace a document and ALL its chunks atomically. chunks: [{ord, heading, text, text_hash, embedding, model}]."""
        acl = acl_text(groups)
        public = 0 if acl else 1
        ts = now()
        with self.tx():
            existing = self._one("SELECT id, version FROM documents WHERE tenant_id = ? AND source = ?",
                                 (tenant_id, source))
            if existing:
                doc_id, version, created = existing["id"], existing["version"] + 1, False
                self._exec("UPDATE documents SET title = ?, text = ?, content_hash = ?, is_public = ?, acl = ?, "
                           "version = ?, updated_at = ? WHERE id = ? AND tenant_id = ?",
                           (title, text, content_hash, public, acl, version, ts, doc_id, tenant_id))
                self._exec("DELETE FROM chunks WHERE document_id = ? AND tenant_id = ?", (doc_id, tenant_id))
            else:
                doc_id, version, created = new_id(), 1, True
                self._exec("INSERT INTO documents (id, tenant_id, source, title, text, content_hash, is_public, acl, "
                           "version, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (doc_id, tenant_id, source, title, text, content_hash, public, acl, version, ts, ts))
            for c in chunks:
                emb = c.get("embedding")
                self._exec("INSERT INTO chunks (id, tenant_id, document_id, source, title, ord, heading, text, "
                           "text_hash, is_public, acl, embedding_model, embedding, created_at) "
                           f"VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, {self.emb_insert}, ?)",
                           (new_id(), tenant_id, doc_id, source, title, c["ord"], c.get("heading", ""), c["text"],
                            c["text_hash"], public, acl, c.get("model", "") if emb is not None else "",
                            self._enc(emb) if emb is not None else None, ts))
        return {"document_id": doc_id, "version": version, "created": created}

    def delete_document(self, tenant_id: str, source: str) -> bool:
        with self.tx():
            row = self._one("SELECT id FROM documents WHERE tenant_id = ? AND source = ?", (tenant_id, source))
            if not row:
                return False
            self._exec("DELETE FROM chunks WHERE document_id = ? AND tenant_id = ?", (row["id"], tenant_id))
            self._exec("DELETE FROM documents WHERE id = ? AND tenant_id = ?", (row["id"], tenant_id))
        return True

    def corpus_version(self, tenant_id: str) -> str:
        row = self._one("SELECT COUNT(*) AS n, COALESCE(MAX(created_at), 0) AS m FROM chunks WHERE tenant_id = ?",
                        (tenant_id,))
        return f"{int(row['n'])}:{float(row['m']):.6f}"

    def load_chunks(self, tenant_id: str, groups, with_embeddings: bool = False, model: str | None = None):
        clause, params = _acl_clause(groups)
        emb = f", {self.emb_select}" if with_embeddings else ""
        extra, extra_params = ("", [])
        if with_embeddings:
            extra = " AND embedding IS NOT NULL"
            if model:
                extra += " AND embedding_model = ?"
                extra_params.append(model)
        rows = self._all(f"SELECT id, document_id, source, title, ord, heading, text, is_public, acl{emb} "
                         f"FROM chunks WHERE tenant_id = ? AND {clause}{extra} ORDER BY source, ord",
                         (tenant_id, *params, *extra_params))
        for r in rows:
            r["groups"] = acl_list(r.pop("acl"))
            if with_embeddings:
                r["embedding"] = self._dec(r["embedding"])
        return rows

    def vector_search(self, tenant_id: str, groups, qvec, k: int, model: str):
        """[(chunk_row, cosine_score)] best first. Brute force over this caller's visible chunks (fine for thousands);
        PgStore overrides it with an HNSW index query."""
        key = (tenant_id, ",".join(clean_groups(groups)), model)
        version = self.corpus_version(tenant_id)
        with self._vlock:
            cached = self._vcache.get(key)
        if cached is None or cached[0] != version:
            rows = self.load_chunks(tenant_id, groups, with_embeddings=True, model=model)
            matrix = np.stack([r["embedding"] for r in rows]) if rows else np.zeros((0, 1), dtype=np.float32)
            cached = (version, rows, matrix)
            with self._vlock:
                self._vcache[key] = cached
        _, rows, matrix = cached
        if not rows:
            return []
        scores = matrix @ np.asarray(qvec, dtype=np.float32)
        order = np.argsort(-scores)[:k]
        return [(rows[int(i)], float(scores[int(i)])) for i in order]

    def chunks_needing_embedding(self, tenant_id: str, model: str, limit: int = 100):
        return self._all("SELECT id, title, heading, text FROM chunks WHERE tenant_id = ? AND "
                         "(embedding IS NULL OR embedding_model <> ?) LIMIT ?", (tenant_id, model, limit))

    def set_chunk_embedding(self, tenant_id: str, chunk_id: str, model: str, vec) -> None:
        self._exec(f"UPDATE chunks SET embedding = {self.emb_insert}, embedding_model = ? WHERE id = ? AND tenant_id = ?",
                   (self._enc(vec), model, chunk_id, tenant_id))

    # -- conversations (memory) -----------------------------------------------------------------
    def create_conversation(self, tenant_id: str, key_id: str) -> str:
        cid = new_id()
        self._exec("INSERT INTO conversations (id, tenant_id, key_id, created_at) VALUES (?, ?, ?, ?)",
                   (cid, tenant_id, key_id, now()))
        return cid

    def get_conversation(self, tenant_id: str, key_id: str, conversation_id: str):
        """Only the key that started a conversation can read or continue it (other users of the tenant cannot)."""
        return self._one("SELECT * FROM conversations WHERE id = ? AND tenant_id = ? AND key_id = ?",
                         (conversation_id, tenant_id, key_id))

    def add_message(self, tenant_id, conversation_id, role, content, meta=None) -> str:
        mid = new_id()
        self._exec("INSERT INTO messages (id, conversation_id, tenant_id, role, content, meta, created_at) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (mid, conversation_id, tenant_id, role, content, jdump(meta or {}), now()))
        return mid

    def recent_messages(self, tenant_id: str, conversation_id: str, limit: int = 6):
        rows = self._all("SELECT id, role, content, meta, created_at FROM messages WHERE tenant_id = ? AND "
                         "conversation_id = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                         (tenant_id, conversation_id, limit))
        rows.reverse()
        for r in rows:
            r["meta"] = jload(r["meta"], {})
        return rows

    # -- feedback, audit, usage -----------------------------------------------------------------
    def add_feedback(self, tenant_id, key_id, message_id, rating, comment=None) -> bool:
        owned = self._one("SELECT m.id FROM messages m JOIN conversations c ON c.id = m.conversation_id "
                          "WHERE m.id = ? AND c.tenant_id = ? AND c.key_id = ? AND m.role = 'assistant'",
                          (message_id, tenant_id, key_id))
        if not owned:
            return False
        self._exec("INSERT INTO feedback (id, tenant_id, message_id, key_id, rating, comment, created_at) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?)", (new_id(), tenant_id, message_id, key_id, rating, comment, now()))
        return True

    def feedback_stats(self, tenant_id: str) -> dict:
        row = self._one("SELECT COALESCE(SUM(CASE WHEN rating = 1 THEN 1 ELSE 0 END), 0) AS up, "
                        "COALESCE(SUM(CASE WHEN rating = -1 THEN 1 ELSE 0 END), 0) AS down "
                        "FROM feedback WHERE tenant_id = ?", (tenant_id,))
        return {"up": int(row["up"]), "down": int(row["down"])}

    def add_audit(self, tenant_id: str, actor: str, action: str, detail: str = "") -> None:
        self._exec("INSERT INTO audit_log (id, tenant_id, actor, action, detail, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                   (new_id(), tenant_id, actor, action, detail[:500], now()))

    def recent_audit(self, tenant_id: str, limit: int = 50):
        return self._all("SELECT actor, action, detail, created_at FROM audit_log WHERE tenant_id = ? "
                         "ORDER BY created_at DESC LIMIT ?", (tenant_id, limit))

    def add_usage(self, tenant_id: str, key_id: str, tokens: int, cost_usd: float) -> None:
        self._exec("INSERT INTO usage (id, tenant_id, key_id, tokens, cost_usd, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                   (new_id(), tenant_id, key_id, int(tokens), float(cost_usd), now()))

    def spent_since(self, tenant_id: str, key_id: str, since: float):
        row = self._one("SELECT COALESCE(SUM(tokens), 0) AS t, COALESCE(SUM(cost_usd), 0) AS c FROM usage "
                        "WHERE tenant_id = ? AND key_id = ? AND created_at >= ?", (tenant_id, key_id, since))
        return int(row["t"]), float(row["c"])

    def stats(self, tenant_id: str) -> dict:
        def count(table):
            return int(self._one(f"SELECT COUNT(*) AS n FROM {table} WHERE tenant_id = ?", (tenant_id,))["n"])
        return {"documents": count("documents"), "chunks": count("chunks"), "conversations": count("conversations"),
                "messages": count("messages"), **{"feedback_" + k: v for k, v in self.feedback_stats(tenant_id).items()}}

    def purge_before(self, before: float) -> dict:
        """Retention: delete old messages, usage and audit rows (all tenants). Supabase's free database is 500 MB."""
        out = {}
        for table in ("messages", "usage", "audit_log"):
            out[table] = self._exec(f"DELETE FROM {table} WHERE created_at < ?", (before,))
        return out
