import numpy as np
import pytest

from agentic_enterprise_rag.store import SqliteStore, acl_list, acl_text
from agentic_enterprise_rag.store.base import _acl_clause
from agentic_enterprise_rag.store.postgres import qmark_to_format, text_to_vec, vec_to_text
from agentic_enterprise_rag.store.schema import TABLE_NAMES, postgres_migration, postgres_statements, tables

DIM = 16


def vec(i):
    v = np.zeros(DIM, dtype=np.float32)
    v[i % DIM] = 1.0
    return v


def chunk(i, text="body", heading="h", model="m"):
    return {"ord": i, "heading": heading, "text": f"{text} {i}", "text_hash": f"hash{i}-{text}",
            "embedding": vec(i), "model": model}


@pytest.fixture
def store():
    s = SqliteStore(":memory:", dim=DIM)
    s.init_schema()
    yield s
    s.close()


@pytest.fixture
def tid(store):
    return store.create_tenant("acme")


def test_acl_text_roundtrip():
    assert acl_text(["hr", "finance"]) == ",finance,hr," and acl_text([]) == ""
    assert acl_list(",finance,hr,") == ["finance", "hr"] and acl_list("") == []


def test_acl_clause_is_parameterised():
    sql, params = _acl_clause(["hr"], "c")
    assert "c.is_public = 1" in sql and "c.acl LIKE ?" in sql and params == ["%,hr,%"]
    with pytest.raises(ValueError):
        _acl_clause(["x' OR '1'='1"])


def test_tenant_creation_is_idempotent(store):
    assert store.create_tenant("a") == store.create_tenant("a") != store.create_tenant("b")


def test_upsert_creates_then_versions(store, tid):
    r1 = store.upsert_document(tid, "a.md", "A", "text", "h1", [], [chunk(0), chunk(1)])
    r2 = store.upsert_document(tid, "a.md", "A", "text2", "h2", [], [chunk(0, "new")])
    assert r1["created"] and r1["version"] == 1 and not r2["created"] and r2["version"] == 2
    assert len(store.load_chunks(tid, [])) == 1                 # old chunks replaced, none left behind


def test_upsert_is_atomic(store, tid):
    store.upsert_document(tid, "a.md", "A", "text", "h1", [], [chunk(0)])
    bad = [chunk(0, "ok"), {**chunk(1), "embedding": np.zeros(3, dtype=np.float32)}]     # wrong dimension -> raises
    with pytest.raises(ValueError):
        store.upsert_document(tid, "a.md", "A", "changed", "h2", [], bad)
    doc = store.get_document(tid, "a.md")
    assert doc["content_hash"] == "h1" and doc["version"] == 1          # rolled back completely
    assert [c["text"] for c in store.load_chunks(tid, [])] == ["body 0"]


def test_acl_hides_documents_everywhere(store, tid):
    store.upsert_document(tid, "pub.md", "Pub", "t", "h", [], [chunk(0, "pub")])
    store.upsert_document(tid, "hr.md", "HR", "salary secret", "h", ["hr"], [chunk(1, "hr")])
    assert {d["source"] for d in store.list_documents(tid, [])} == {"pub.md"}
    assert {d["source"] for d in store.list_documents(tid, ["hr"])} == {"pub.md", "hr.md"}
    assert {d["source"] for d in store.list_documents(tid, None)} == {"pub.md", "hr.md"}
    assert store.read_document(tid, [], "hr.md") is None
    assert store.read_document(tid, ["hr"], "hr.md")["text"] == "salary secret"
    assert store.read_document(tid, [], "missing.md") is None          # same answer as "forbidden"
    assert {c["source"] for c in store.load_chunks(tid, [])} == {"pub.md"}
    hits = store.vector_search(tid, [], vec(1), 5, "m")
    assert all(r["source"] == "pub.md" for r, _ in hits)
    assert any(r["source"] == "hr.md" for r, _ in store.vector_search(tid, ["hr"], vec(1), 5, "m"))


def test_group_like_does_not_match_substrings(store, tid):
    store.upsert_document(tid, "x.md", "X", "t", "h", ["hr-eu"], [chunk(0)])
    assert store.list_documents(tid, ["hr"]) == []
    assert len(store.list_documents(tid, ["hr-eu"])) == 1


def test_tenants_are_isolated(store):
    a, b = store.create_tenant("a"), store.create_tenant("b")
    store.upsert_document(a, "same.md", "A", "alpha", "h", [], [chunk(0)])
    store.upsert_document(b, "same.md", "B", "beta", "h", [], [chunk(1)])
    assert store.read_document(a, [], "same.md")["text"] == "alpha"
    assert store.read_document(b, [], "same.md")["text"] == "beta"
    assert store.delete_document(a, "same.md") and store.get_document(b, "same.md")
    assert len(store.vector_search(b, [], vec(1), 5, "m")) == 1 and store.vector_search(a, [], vec(1), 5, "m") == []


def test_vector_search_orders_by_cosine_and_filters_by_model(store, tid):
    store.upsert_document(tid, "a.md", "A", "t", "h", [], [chunk(0), chunk(1), chunk(2, model="other")])
    found = store.vector_search(tid, [], vec(1), 3, "m")
    assert found[0][0]["ord"] == 1 and found[0][1] == pytest.approx(1.0)
    assert all(r["ord"] != 2 for r, _ in found)                       # a different model's vectors are never mixed in


def test_vector_cache_follows_corpus_version(store, tid):
    store.upsert_document(tid, "a.md", "A", "t", "h", [], [chunk(0)])
    v1 = store.corpus_version(tid)
    assert len(store.vector_search(tid, [], vec(0), 5, "m")) == 1
    store.upsert_document(tid, "b.md", "B", "t", "h", [], [chunk(1)])
    assert store.corpus_version(tid) != v1
    assert len(store.vector_search(tid, [], vec(0), 5, "m")) == 2     # not served from the stale matrix


def test_chunk_embedding_cache_and_reembed_queue(store, tid):
    store.upsert_document(tid, "a.md", "A", "t", "h", [], [chunk(0), {**chunk(1), "embedding": None}])
    doc = store.get_document(tid, "a.md")
    cached = store.chunk_embedding_cache(tid, doc["id"])
    assert list(cached) == ["hash0-body"] and cached["hash0-body"][0] == "m"
    todo = store.chunks_needing_embedding(tid, "m")
    assert len(todo) == 1
    store.set_chunk_embedding(tid, todo[0]["id"], "m", vec(5))
    assert store.chunks_needing_embedding(tid, "m") == []
    assert len(store.chunks_needing_embedding(tid, "new-model")) == 2


def test_wrong_dimension_is_refused(store):
    with pytest.raises(ValueError):
        store._enc(np.zeros(DIM + 1))


def test_conversations_belong_to_a_key(store, tid):
    cid = store.create_conversation(tid, "key-a")
    assert store.get_conversation(tid, "key-a", cid) and store.get_conversation(tid, "key-b", cid) is None
    store.add_message(tid, cid, "user", "q")
    mid = store.add_message(tid, cid, "assistant", "a", {"x": 1})
    rows = store.recent_messages(tid, cid)
    assert [r["role"] for r in rows] == ["user", "assistant"] and rows[1]["meta"] == {"x": 1}
    assert store.add_feedback(tid, "key-a", mid, 1, "nice")
    assert not store.add_feedback(tid, "key-b", mid, -1)             # someone else's message
    assert store.feedback_stats(tid) == {"up": 1, "down": 0}


def test_feedback_only_on_assistant_messages(store, tid):
    cid = store.create_conversation(tid, "k")
    uid = store.add_message(tid, cid, "user", "q")
    assert not store.add_feedback(tid, "k", uid, 1)


def test_audit_usage_stats_and_retention(store, tid):
    store.add_audit(tid, "k", "act", "x" * 900)
    assert len(store.recent_audit(tid)[0]["detail"]) == 500
    store.add_usage(tid, "k", 10, 0.5)
    store.add_usage(tid, "k", 5, 0.25)
    assert store.spent_since(tid, "k", 0) == (15, 0.75)
    assert store.stats(tid)["documents"] == 0
    import time
    out = store.purge_before(time.time() + 10)
    assert out["usage"] == 2 and out["audit_log"] == 1 and store.spent_since(tid, "k", 0) == (0, 0.0)


def test_key_listing_and_revocation_scoped_to_tenant(store):
    a, b = store.create_tenant("a"), store.create_tenant("b")
    kid = store.add_api_key(a, "h1", "rk_aaaaaaa", "viewer", ["hr"])
    assert not store.revoke_api_key(b, kid)                          # other tenant cannot revoke
    assert store.revoke_api_key(a, kid) and not store.revoke_api_key(a, kid)
    assert store.list_keys(a)[0]["revoked_at"] is not None and store.list_keys(b) == []


def test_ping(store):
    assert store.ping()
    store.close()
    assert not store.ping()


# ---- Postgres helpers (pure functions: the server itself is NOT tested here) -------------------
def test_qmark_to_format():
    assert qmark_to_format("a = ? AND b LIKE '%x%' AND c = ?") == "a = %s AND b LIKE '%%x%%' AND c = %s"


def test_vector_text_encoding_roundtrip():
    v = np.array([0.1, -0.25, 3.0], dtype=np.float32)
    text = vec_to_text(v)
    assert text.startswith("[") and text.endswith("]")
    assert np.allclose(text_to_vec(text), v, atol=1e-6) and text_to_vec(None) is None


def test_postgres_schema_has_pgvector_hnsw_and_rls():
    stmts = postgres_statements(768)
    joined = "\n".join(stmts)
    assert stmts[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert "vector(768)" in joined and "USING hnsw (embedding vector_cosine_ops)" in joined
    for t in TABLE_NAMES:
        assert f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY" in joined
    assert "REVOKE ALL" in joined


def test_dimension_flows_into_the_schema():
    assert "vector(384)" in postgres_migration(384) and "vector(768)" not in postgres_migration(384)
    assert any("embedding BLOB" in s for s in tables("sqlite", 8))
