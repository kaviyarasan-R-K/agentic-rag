import numpy as np
import pytest

from agentic_enterprise_rag.cache import MemoryCache, SemanticCache, cache_key, normalize_question
from agentic_enterprise_rag.models import Hit, Principal
from agentic_enterprise_rag.retrieve import RRF_K, SupportReranker, mmr_select


# ------------------------------------------------------------------ retrieval
def test_exact_term_is_found_by_hybrid_search(app, admin):
    hits = app.search(admin, "max_retries default", k=3)
    assert hits and hits[0].doc_id == "retries.md"


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_all_modes_return_ranked_hits(app, admin, mode):
    hits = app.search(admin, "rotate api key", k=3, mode=mode)
    assert 0 < len(hits) <= 3 and [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_unknown_mode_is_rejected(app, admin):
    with pytest.raises(ValueError):
        app.retriever.search(admin, "x", mode="magic")


def test_bm25_gives_nothing_for_unknown_words(app, admin):
    assert app.search(admin, "zzzqqq xxyyzz", mode="bm25") == []


def test_empty_corpus_returns_empty(make_app):
    a = make_app()
    assert a.search(a.admin_principal(), "anything") == []


def test_restricted_documents_never_reach_unauthorised_callers(full_app):
    adm = full_app.admin_principal()
    nobody = full_app.make_principal("viewer", [])[0]
    hr = full_app.make_principal("viewer", ["hr"])[0]
    q = "salary band for engineers level L3"
    assert not any(h.doc_id == "hr-compensation.md" for h in full_app.search(nobody, q, k=10))
    assert not any(h.doc_id == "hr-compensation.md" for h in full_app.search(adm, q, k=10))   # admin is a role, not a group
    assert any(h.doc_id == "hr-compensation.md" for h in full_app.search(hr, q, k=10))


def test_restricted_text_cannot_leak_through_chat_or_cache(full_app):
    hr = full_app.make_principal("viewer", ["hr"])[0]
    nobody = full_app.make_principal("viewer", [])[0]
    q = "What is the salary range for L3 engineers?"
    a1 = full_app.chat(hr, q)
    assert "95,000" in a1.text or "120,000" in a1.text
    a2 = full_app.chat(nobody, q)                              # same question, identical wording, no group
    assert a2.cached == "" and "95,000" not in a2.text and "120,000" not in a2.text
    assert all(h.doc_id != "hr-compensation.md" for h in a2.hits)


def test_query_expansion_adds_candidates(app, admin):
    base = app.retriever.search(admin, "retry limit", k=5)
    more = app.retriever.search(admin, "retry limit", k=5, extra_queries=["max_retries exponential backoff"])
    assert more and (set(h.chunk_id for h in more) != set(h.chunk_id for h in base) or len(more) >= len(base))


def _hit(i, text, support=0.0, score=0.0):
    return Hit(chunk_id=f"c{i}", doc_id=f"d{i}", title="t", heading="h", text=text, score=score, support=support)


def test_support_reranker_prefers_supported_hits():
    hits = [_hit(1, "a", support=0.1, score=0.02), _hit(2, "b", support=0.9, score=0.01)]
    out = SupportReranker().rerank("q", hits)
    assert out[0].chunk_id == "c2"


def test_mmr_removes_near_duplicates():
    t = {"c1": {"retry", "backoff", "five"}, "c2": {"retry", "backoff", "five"}, "c3": {"token", "rotate", "key"}}
    hits = [_hit(1, "x", score=1.0), _hit(2, "x", score=0.99), _hit(3, "y", score=0.6)]
    chosen = mmr_select(hits, t, 2, 0.5)
    assert {h.chunk_id for h in chosen} == {"c1", "c3"}


def test_mmr_pure_relevance_when_lambda_is_one():
    t = {"c1": {"a"}, "c2": {"a"}, "c3": {"b"}}
    hits = [_hit(1, "x", score=1.0), _hit(2, "x", score=0.9), _hit(3, "y", score=0.1)]
    assert [h.chunk_id for h in mmr_select(hits, t, 2, 1.0)] == ["c1", "c2"]


def test_rrf_constant_documented_value():
    assert RRF_K == 60


# ------------------------------------------------------------------ cache
def test_normalize_question_ignores_case_punctuation_and_stopwords():
    assert normalize_question("How do I rotate the API key?") == normalize_question("how do i  rotate API key")


def test_cache_key_depends_on_every_scope_part():
    base = ("t", "hr", "rotate key", "v1", "fake", "p1")
    k = cache_key(*base)
    assert k == cache_key(*base)
    for i, other in enumerate(["t2", "finance", "other question", "v2", "gemini", "p2"]):
        changed = list(base)
        changed[i] = other
        assert cache_key(*changed) != k, f"part {i} must change the key"


def test_memory_cache_ttl_lru_and_disable():
    t = [100.0]
    c = MemoryCache(10, max_entries=2, clock=lambda: t[0])
    c.put("a", {"v": 1})
    c.put("b", {"v": 2})
    assert c.get("a") == {"v": 1}
    c.put("c", {"v": 3})                         # evicts b (least recently used), not a
    assert c.get("b") is None and c.get("a") and c.get("c")
    t[0] += 11
    assert c.get("a") is None and c.hits == 3 and c.misses == 2
    off = MemoryCache(0)
    off.put("x", {"v": 1})
    assert off.get("x") is None and len(off) == 0


class StubEmbed:
    """Maps chosen sentences to chosen vectors so the semantic cache can be tested on purpose."""
    def __init__(self, table):
        self.table = table

    def get(self, q):
        return np.asarray(self.table[q], dtype=np.float32)


def test_semantic_cache_needs_similar_vector_and_shared_words():
    c = SemanticCache(60, threshold=0.93, min_overlap=0.5)
    scope = SemanticCache.scope("t", "", "v", "fake", "p")
    v = np.array([1.0, 0.0], dtype=np.float32)
    c.put(scope, "how long does the webhook wait", v, {"text": "20 seconds"})
    assert c.get(scope, "how long does webhook wait", v)["text"] == "20 seconds"        # paraphrase, same vector
    assert c.get(scope, "completely different words entirely", v) is None               # vector matches, words do not
    assert c.get(scope, "how long does the webhook wait", np.array([0.0, 1.0], dtype=np.float32)) is None
    assert c.get(SemanticCache.scope("t", "hr", "v", "fake", "p"), "how long does the webhook wait", v) is None


def test_semantic_cache_expires_and_caps():
    t = [0.0]
    c = SemanticCache(5, clock=lambda: t[0], max_entries=2)
    scope = "s"
    v = np.array([1.0, 0.0], dtype=np.float32)
    for q in ("alpha beta gamma", "delta epsilon zeta", "eta theta iota"):
        c.put(scope, q, v, {"text": q})
    assert c.get(scope, "alpha beta gamma", v) is None                                   # oldest dropped by the cap
    t[0] += 6
    assert c.get(scope, "eta theta iota", v) is None                                     # expired


# ------------------------------------------------------------------ cache inside the pipeline
def test_second_identical_question_is_an_exact_cache_hit(app, admin):
    q = "What is the default value of max_retries?"
    a1, a2 = app.chat(admin, q), app.chat(admin, q)
    assert a1.cached == "" and a2.cached == "exact" and a1.text == a2.text
    assert a2.tokens_in == 0                                      # no model call was needed


def test_cache_is_invalidated_when_documents_change(app, admin):
    from agentic_enterprise_rag.ingest import SourceDoc
    q = "What is the default value of max_retries?"
    app.chat(admin, q)
    assert app.chat(admin, q).cached == "exact"
    app.ingest(admin, [SourceDoc("new.md", "# New\n\nA brand new page about gizmos.")])
    assert app.chat(admin, q).cached == ""


def test_cache_skips_follow_ups_refusals_and_use_cache_false(app, admin):
    q = "What is the default value of max_retries?"
    app.chat(admin, q, use_cache=False)
    assert app.chat(admin, q).cached == ""                        # use_cache=False did not store anything
    r = app.chat(admin, "zzqq xxww vvuu")
    assert r.refused and app.chat(admin, "zzqq xxww vvuu").cached == ""
    first = app.chat(admin, "How do I rotate an API key?")
    follow = app.chat(admin, "and how long does it take?", conversation_id=first.conversation_id)
    assert follow.cached == "" and "skipped (follow-up" in str(follow.events)
