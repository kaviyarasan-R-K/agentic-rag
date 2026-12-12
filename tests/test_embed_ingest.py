import numpy as np
import pytest

from agentic_enterprise_rag.config import Settings
from agentic_enterprise_rag.embed import CachedEmbedder, EmbeddingError, HashingEmbedder, make_embedder
from agentic_enterprise_rag.ingest import (SourceDoc, embed_input, html_to_text, ingest_documents, load_directory, make_chunks,
                         parse_front_matter, parse_markdown, reembed_all, split_words)
from agentic_enterprise_rag.store import SqliteStore


def test_hashing_embedder_is_deterministic_unit_length_and_semantic_enough():
    e = HashingEmbedder(64)
    a, b = e.embed(["reset my password"]), e.embed(["reset my password"])
    assert np.array_equal(a, b) and np.linalg.norm(a[0]) == pytest.approx(1.0, abs=1e-5)
    sim_same = float(e.embed(["rotate the api key"])[0] @ e.embed(["how to rotate an api key"])[0])
    sim_other = float(e.embed(["rotate the api key"])[0] @ e.embed(["invoice payment schedule"])[0])
    assert sim_same > sim_other


def test_embedder_handles_empty_text():
    out = HashingEmbedder(32).embed([""])
    assert out.shape == (1, 32) and not np.isnan(out).any()


def test_cached_embedder_counts_hits_and_preserves_order():
    inner = HashingEmbedder(32)
    calls = []
    orig = inner.embed
    inner.embed = lambda texts, kind="document": (calls.append(list(texts)), orig(texts, kind))[1]
    c = CachedEmbedder(inner)
    first = c.embed(["a b", "c d"])
    second = c.embed(["c d", "e f", "a b"])
    assert calls == [["a b", "c d"], ["e f"]] and c.hits == 2
    assert np.allclose(second[0], first[1]) and np.allclose(second[2], first[0])
    assert c.embed([]).shape == (0, 32)


def test_cached_embedder_separates_query_and_document_kinds():
    class Kinds:
        dim, name = 4, "k"

        def embed(self, texts, kind="document"):
            return np.full((len(texts), 4), 1.0 if kind == "query" else 2.0, dtype=np.float32)
    c = CachedEmbedder(Kinds())
    assert c.embed(["x"], "query")[0][0] == 1.0 and c.embed(["x"], "document")[0][0] == 2.0


def test_cached_embedder_evicts_but_still_returns_every_row():
    inner = HashingEmbedder(16)
    c = CachedEmbedder(inner, max_entries=2)
    out = c.embed(["a", "b", "c"])                   # 3 new texts, room for 2: used to raise KeyError
    assert len(c._data) == 2 and out.shape == (3, 16)
    assert np.allclose(out, inner.embed(["a", "b", "c"]))


def test_make_embedder_checks_dimension():
    assert make_embedder(Settings(embedding_dim=64)).dim == 64
    assert make_embedder(Settings()).name == "hashing-768"


# ------------------------------------------------------------------ loaders and chunking
def test_front_matter():
    meta, body = parse_front_matter("---\ntitle: Salary\naccess: hr, finance\n---\n# Body\ntext")
    assert meta == {"title": "Salary", "access": "hr, finance"} and body.startswith("# Body")
    assert parse_front_matter("# no front matter")[0] == {}
    assert parse_front_matter("---\nnever closed\ntext")[0] == {}


def test_html_to_text_drops_scripts_and_keeps_headings():
    out = html_to_text("<h1>Title</h1><script>alert(1)</script><p>Hello <b>world</b></p><style>x{}</style>")
    assert "alert" not in out and "x{}" not in out and "# Title" in out and "Hello world" in out


def test_parse_markdown_ignores_headings_in_code_fences():
    text = "# Top\nintro\n## Sec\n```\n# not a heading\n```\nbody"
    title, sections = parse_markdown(text, "fallback")
    assert title == "Top" and [h for h, _ in sections] == ["Top", "Sec"]
    assert "# not a heading" in sections[1][1]
    assert parse_markdown("just text", "Fallback")[0] == "Fallback"


def test_split_words_windows_overlap_and_validation():
    text = " ".join(f"w{i}" for i in range(25))
    parts = split_words(text, 10, 2)
    assert parts[0].split()[-2:] == parts[1].split()[:2] and sum(len(p.split()) for p in parts) >= 25
    assert split_words("", 10, 2) == [] and split_words("a b", 10, 2) == ["a b"]
    with pytest.raises(ValueError):
        split_words("a b c", 5, 5)


def test_make_chunks_dedupes_and_orders():
    chunks = make_chunks("T", [("H", "same words here"), ("H", "same words here"), ("J", "other")], 50, 5)
    assert [c["ord"] for c in chunks] == [0, 1] and len(chunks) == 2
    assert len({c["text_hash"] for c in chunks}) == 2


def test_embed_input_contains_title_and_heading():
    assert embed_input("Guide", "Retries", "set it to 5") == "Guide > Retries. set it to 5"
    assert embed_input("", "", "x") == "x"


def test_load_directory_reads_access_and_reports_skips(tmp_path):
    (tmp_path / "a.md").write_text("---\ntitle: A\naccess: HR\n---\n# A\nhello")
    (tmp_path / "b.txt").write_text("plain")
    (tmp_path / "empty.md").write_text("   ")
    (tmp_path / "bad.md").write_bytes(b"\xff\xfe\x00bad")
    (tmp_path / "ignored.png").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.html").write_text("<h1>C</h1><p>page</p>")
    docs, skipped = load_directory(tmp_path)
    by = {d.source: d for d in docs}
    assert set(by) == {"a.md", "b.txt", "sub/c.html"} and by["a.md"].access == ["hr"] and by["a.md"].title == "A"
    assert any("empty.md" in s for s in skipped) and any("bad.md" in s for s in skipped)


# ------------------------------------------------------------------ pipeline
@pytest.fixture
def parts():
    s = Settings(embedding_dim=32, chunk_words=30, chunk_overlap=5)
    store = SqliteStore(":memory:", dim=32)
    store.init_schema()
    return s, store, store.create_tenant("t"), HashingEmbedder(32)


def test_ingest_is_idempotent(parts):
    s, store, tid, emb = parts
    docs = [SourceDoc("a.md", "# A\n\nfirst paragraph about apples."), SourceDoc("b.md", "# B\n\nbananas grow in bunches.")]
    r1 = ingest_documents(store, tid, docs, emb, s)
    r2 = ingest_documents(store, tid, docs, emb, s)
    assert r1.docs_new == 2 and r1.chunks_embedded >= 2
    assert r2.docs_unchanged == 2 and r2.chunks_embedded == 0 and r2.docs_new == 0


def test_edit_reembeds_only_changed_chunks(parts):
    s, store, tid, emb = parts
    old = "# A\n\n## One\nstable section text.\n\n## Two\noriginal text."
    ingest_documents(store, tid, [SourceDoc("a.md", old)], emb, s)
    new = old.replace("original text.", "edited text now.")
    r = ingest_documents(store, tid, [SourceDoc("a.md", new)], emb, s)
    assert r.docs_updated == 1 and r.chunks_reused == 1 and r.chunks_embedded == 1


def test_changing_only_access_counts_as_a_change(parts):
    s, store, tid, emb = parts
    ingest_documents(store, tid, [SourceDoc("a.md", "# A\n\nbody text")], emb, s)
    r = ingest_documents(store, tid, [SourceDoc("a.md", "# A\n\nbody text", access=["hr"])], emb, s)
    assert r.docs_updated == 1 and store.get_document(tid, "a.md")["groups"] == ["hr"]
    assert r.chunks_reused == 1                                       # same text, so no new embedding needed


def test_prune_removes_missing_documents(parts):
    s, store, tid, emb = parts
    ingest_documents(store, tid, [SourceDoc("a.md", "# A\n\nx y z"), SourceDoc("b.md", "# B\n\np q r")], emb, s)
    r = ingest_documents(store, tid, [SourceDoc("a.md", "# A\n\nx y z")], emb, s, prune=True)
    assert r.docs_removed == 1 and [d["source"] for d in store.list_documents(tid)] == ["a.md"]


def test_secrets_and_pii_are_removed_before_indexing(parts):
    s, store, tid, emb = parts
    text = "# Contact\n\nEmail jane.doe@example.com or call 415-555-0134. Key AKIAABCDEFGHIJKLMNOP is old."
    r = ingest_documents(store, tid, [SourceDoc("c.md", text)], emb, s)
    stored = store.read_document(tid, [], "c.md")["text"]
    chunks = " ".join(c["text"] for c in store.load_chunks(tid, []))
    assert r.redacted_docs == 1
    assert ingest_documents(store, tid, [SourceDoc("c.md", text)], emb, s).redacted_docs == 0      # unchanged: nothing rewritten
    for secret in ("jane.doe@example.com", "415-555-0134", "AKIAABCDEFGHIJKLMNOP"):
        assert secret not in stored and secret not in chunks


def test_redaction_can_be_switched_off(parts):
    s, store, tid, emb = parts
    s2 = s.model_copy(update={"redact_ingest": False})
    ingest_documents(store, tid, [SourceDoc("c.md", "# C\n\nmail jane@example.com")], emb, s2)
    assert "jane@example.com" in store.read_document(tid, [], "c.md")["text"]


def test_oversized_and_empty_documents_are_skipped(parts):
    s, store, tid, emb = parts
    s2 = s.model_copy(update={"max_upload_chars": 1000})
    r = ingest_documents(store, tid, [SourceDoc("big.md", "x " * 2000), SourceDoc("e.md", "   ")], emb, s2)
    assert len(r.skipped) == 2 and r.docs_new == 0


def test_reembed_all_after_model_change(parts):
    s, store, tid, emb = parts
    ingest_documents(store, tid, [SourceDoc("a.md", "# A\n\none two three"), SourceDoc("b.md", "# B\n\nfour five six")], emb, s)
    other = HashingEmbedder(32)
    other.name = "hashing-v2"
    assert reembed_all(store, tid, other) == 2
    assert reembed_all(store, tid, other) == 0
    assert all(c["embedding"] is not None for c in store.load_chunks(tid, [], with_embeddings=True, model="hashing-v2"))
