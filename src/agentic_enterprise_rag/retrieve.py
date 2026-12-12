
import threading
import time
from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .models import Hit, Principal
from .textutil import tokenize

RRF_K = 60


@dataclass
class _Index:
    version: str
    rows: list
    token_sets: list
    bm25: BM25


def support_score(question_tokens, chunk_token_set, bm25: BM25) -> float:
    """Share of the question's vocabulary (weighted by rarity) found in the chunk. A question full of words the corpus has
    never seen scores near 0, which is how we notice 'this is not in the documents'."""
    words = set(question_tokens)
    total = sum(bm25.idf_of(w) for w in words)
    if total <= 0:
        return 0.0
    return sum(bm25.idf_of(w) for w in words if w in chunk_token_set) / total


class SupportReranker:
    """Prefer chunks that cover more of the question; ties broken by the fused score."""
    name = "support"

    def rerank(self, query: str, hits: list) -> list:
        for h in hits:                       # support dominates (0..1); the fused score (about 0.01-0.03) only breaks ties
            h.score = h.support + h.score
        return sorted(hits, key=lambda h: -h.score)


class CrossEncoderReranker:
    """UNVERIFIED API (sentence-transformers CrossEncoder, written from the docs; not run by the author).
    A cross-encoder reads question and passage TOGETHER, so it is far more accurate than vectors but too slow to run on the
    whole corpus: that is why it only reorders the small candidate pool."""
    name = "cross-encoder"

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # lazy import

        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list) -> list:
        scores = self._model.predict([(query, h.text) for h in hits])
        for h, s in zip(hits, scores):
            h.score = float(s)
        return sorted(hits, key=lambda h: -h.score)


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def mmr_select(hits: list, token_sets: dict, k: int, lam: float) -> list:
    """Maximal Marginal Relevance: repeatedly take the candidate with the best (lam * relevance - (1-lam) * similarity to
    what we already picked). lam=1 is plain top-k; lower values spread the results out."""
    if not hits:
        return []
    lo, hi = min(h.score for h in hits), max(h.score for h in hits)
    rel = {h.chunk_id: ((h.score - lo) / (hi - lo)) if hi > lo else 1.0 for h in hits}      # min-max to 0..1
    remaining, picked = list(hits), []
    while remaining and len(picked) < k:
        def value(h):
            sim = max((_jaccard(token_sets[h.chunk_id], token_sets[p.chunk_id]) for p in picked), default=0.0)
            return lam * rel[h.chunk_id] - (1 - lam) * sim
        best = max(remaining, key=value)
        picked.append(best)
        remaining.remove(best)
    return picked


class Retriever:
    def __init__(self, store, embedder, settings, reranker=None, metrics=None):
        self.store, self.embedder, self.settings = store, embedder, settings
        self.reranker = reranker if reranker is not None else SupportReranker()
        self.metrics = metrics
        self._indexes: dict = {}
        self._lock = threading.Lock()

    # -- sparse index, built from the chunks THIS caller may see -----------------------------------
    def _index(self, principal: Principal):
        key = (principal.tenant_id, principal.groups_key)
        version = self.store.corpus_version(principal.tenant_id)
        with self._lock:
            idx = self._indexes.get(key)
            if idx is not None and idx.version == version:
                return idx
        rows = self.store.load_chunks(principal.tenant_id, principal.groups)
        if not rows:
            return None
        tokens = [tokenize(f"{r['title']} {r['heading']} {r['text']}") for r in rows]
        idx = _Index(version, rows, [set(t) for t in tokens], BM25(tokens))
        with self._lock:
            self._indexes[key] = idx
        return idx

    def search(self, principal: Principal, query: str, k: int | None = None, mode: str = "hybrid",
               extra_queries=(), rerank: bool = True, mmr: bool = True) -> list[Hit]:
        if mode not in ("hybrid", "vector", "bm25"):
            raise ValueError(f"unknown mode '{mode}'")
        s = self.settings
        k = k or s.top_k
        pool = max(s.candidate_k, k)
        started = time.perf_counter()
        idx = self._index(principal)
        if idx is None:
            return []
        queries = [query] + [q for q in extra_queries if q and q != query]
        q_tokens = tokenize(query)

        ranked_lists, by_id, vec_scores, bm_scores = [], {}, {}, {}
        for q in queries:
            if mode in ("hybrid", "vector"):
                qvec = self.embedder.embed([q], "query")[0]
                found = self.store.vector_search(principal.tenant_id, principal.groups, qvec, pool, self.embedder.name)
                ranked_lists.append([r["id"] for r, _ in found])
                for r, score in found:
                    by_id[r["id"]] = r
                    vec_scores[r["id"]] = max(score, vec_scores.get(r["id"], -1.0))
            if mode in ("hybrid", "bm25"):
                scores = np.array(idx.bm25.scores(tokenize(q)))
                order = [int(i) for i in np.argsort(-scores) if scores[i] > 0][:pool]     # no word overlap = no match
                ranked_lists.append([idx.rows[i]["id"] for i in order])
                for i in order:
                    rid = idx.rows[i]["id"]
                    by_id.setdefault(rid, idx.rows[i])
                    bm_scores[rid] = max(float(scores[i]), bm_scores.get(rid, 0.0))

        fused: dict = {}
        for order in ranked_lists:
            for rank, rid in enumerate(order, 1):
                fused[rid] = fused.get(rid, 0.0) + 1.0 / (RRF_K + rank)
        candidates = sorted(fused.items(), key=lambda kv: -kv[1])[:pool]

        position = {r["id"]: i for i, r in enumerate(idx.rows)}
        hits, token_sets = [], {}
        for rid, score in candidates:
            r = by_id[rid]
            i = position.get(rid)
            toks = idx.token_sets[i] if i is not None else set(tokenize(r["text"]))
            token_sets[rid] = toks
            hits.append(Hit(chunk_id=rid, doc_id=r["source"], title=r["title"], heading=r["heading"], text=r["text"],
                            score=score, vec_score=vec_scores.get(rid, 0.0), bm25_score=bm_scores.get(rid, 0.0),
                            support=support_score(q_tokens, toks, idx.bm25),
                            is_public=bool(r["is_public"]), acl=list(r["groups"])))
        if rerank and hits:
            hits = self.reranker.rerank(query, hits)
        hits = mmr_select(hits, token_sets, k, s.mmr_lambda) if mmr else hits[:k]
        hits = [h for h in hits if principal.can_read(h.is_public, h.acl)]       # defence in depth
        for rank, h in enumerate(hits, 1):
            h.rank = rank
        if self.metrics:
            self.metrics.observe("erag_retrieve_seconds", time.perf_counter() - started, mode=mode)
        return hits
