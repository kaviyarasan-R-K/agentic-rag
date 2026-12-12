"""The RAG pipeline as a graph (corrective RAG):

    guard -> cache_lookup -> [hit] ------------------------------------------------------> finalize
                  | miss
                  v
              rewrite -> retrieve -> grade --ok--> generate -> verify --ok--> finalize
                  ^                    |                          | bad
                  |------- retry -----|                          v
                                       |refuse            extractive_fallback -> finalize
                                       v
                                    refuse -> finalize

  guard      screens the question (prompt injection), removes personal data
  cache      exact, then semantic; scoped by caller's access groups and corpus version
  rewrite    makes a follow-up question stand alone; on a RETRY it also expands the question into paraphrases
  retrieve   hybrid search restricted to what the caller may read
  grade      is the evidence good enough? yes -> answer; no -> retry once with a rewritten query; still no -> refuse
  generate   fenced prompt, model router with fallback; if every model is down: degrade to an extractive answer
  verify     is every sentence supported by the passages? if not, replace with an extractive answer
  finalize   build citations, store in the cache

Every node is a plain function: state -> partial state. Nodes return NEW values and never mutate the state they receive
(LangGraph requires that, and it makes the nodes trivial to test).
"""
import json
from dataclasses import dataclass, field

from ..cache import MemoryCache, SemanticCache, cache_key
from ..generate import REFUSAL, build_prompt, cited_numbers, clean_citations, new_canary, verify_answer
from ..llm import FakeLLM, Prompt
from ..models import Hit
from ..observability.tracer import Tracer
from ..redact import redact_text
from ..router import AllProvidersFailed
from ..security.guard import guard_output, injection_signals
from .spec import END, GraphSpec


@dataclass
class RagContext:
    settings: object
    store: object
    embedder: object
    retriever: object
    router: object
    exact: object = None
    semantic: object = None
    tracer: object = None
    metrics: object = None
    canary: str = field(default_factory=new_canary)

    def __post_init__(self):
        if self.exact is None:
            self.exact = MemoryCache(self.settings.cache_ttl_s)
        if self.semantic is None:
            self.semantic = SemanticCache(self.settings.cache_ttl_s, self.settings.semantic_threshold)
        if self.tracer is None:
            self.tracer = Tracer(None, enabled=False)

    def count(self, name, **labels):
        if self.metrics:
            self.metrics.inc(name, **labels)


def _ev(node: str, detail: str) -> dict:
    return {"node": node, "detail": detail}


def _hit_to_dict(h: Hit) -> dict:
    return {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "title": h.title, "heading": h.heading, "text": h.text,
            "score": h.score, "support": h.support}


def _hit_from_dict(d: dict) -> Hit:
    return Hit(chunk_id=d["chunk_id"], doc_id=d["doc_id"], title=d["title"], heading=d["heading"], text=d["text"],
               score=d["score"], support=d.get("support", 0.0))


def _usage(state, comp) -> dict:
    u = dict(state.get("usage") or {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "model": "", "llm_calls": 0})
    u["tokens_in"] += comp.tokens_in
    u["tokens_out"] += comp.tokens_out
    u["cost_usd"] += comp.cost_usd or 0.0
    u["model"] = comp.model or u["model"]
    u["llm_calls"] += 1
    return u


def build_rag_spec(ctx: RagContext) -> GraphSpec:
    s = ctx.settings

    def guard(state):
        q, flags = state["question"], dict(state.get("flags") or {})
        if injection_signals(q):
            flags["injection_blocked"] = True
            ctx.count("erag_blocked_total", reason="prompt_injection")
            return {"flags": flags, "refused": True, "refusal_reason": "prompt_injection_suspected",
                    "answer_text": "I can't help with that request.",
                    "events": [_ev("guard", "blocked: the question contains instruction-like text")]}
        if s.redact_pii:
            cleaned = redact_text(q)
            if cleaned != q:
                flags["pii_redacted"] = True
                q = cleaned
        return {"question": q, "flags": flags,
                "events": [_ev("guard", "ok" + (" (personal data removed from the question)" if flags.get("pii_redacted") else ""))]}

    def after_guard(state):
        return "blocked" if state.get("refusal_reason") == "prompt_injection_suspected" else "ok"

    def _scope(state):
        p = state["principal"]
        version = ctx.store.corpus_version(p.tenant_id)
        route = ctx.router.route_label(p.key_id)
        return p, version, route

    def cache_lookup(state):
        if not state.get("use_cache", True) or s.cache_ttl_s <= 0:
            return {"events": [_ev("cache", "skipped (disabled)")]}
        if state.get("history"):
            return {"events": [_ev("cache", "skipped (follow-up question: depends on the conversation)")]}
        p, version, route = _scope(state)
        q = state["question"]
        hit, layer = ctx.exact.get(cache_key(p.tenant_id, p.groups_key, q, version, route, s.prompt_version)), "exact"
        if hit is None and s.semantic_cache:
            qvec = ctx.embedder.embed([q], "query")[0]
            hit = ctx.semantic.get(SemanticCache.scope(p.tenant_id, p.groups_key, version, route, s.prompt_version), q, qvec)
            layer = "semantic"
        if hit is None:
            ctx.count("erag_cache_total", result="miss")
            return {"events": [_ev("cache", "miss")]}
        ctx.count("erag_cache_total", result=layer)
        return {"cached": layer, "answer_text": hit["text"], "citations": hit["citations"],
                "hits": [_hit_from_dict(d) for d in hit["hits"]], "refused": False,
                "events": [_ev("cache", f"{layer} hit: no retrieval or model call needed")]}

    def after_cache(state):
        return "hit" if state.get("cached") else "miss"

    def rewrite(state):
        q, hist, p = state["question"], state.get("history") or [], state["principal"]
        standalone, queries, usage, events = q, [], state.get("usage"), []
        if hist:
            try:
                comp = ctx.router.generate(Prompt("Rewrite the user's last question so it can be understood without the "
                                                  "conversation. Output only the rewritten question.",
                                                  json.dumps({"history": hist[-4:], "question": q}), "rewrite",
                                                  {"question": q, "history": hist}), p.key_id)
                standalone = (comp.text.strip().split("\n")[0] or q)[:500]
                usage = _usage({"usage": usage}, comp)
                events.append(_ev("rewrite", f"follow-up made standalone: {standalone!r}"))
            except AllProvidersFailed:
                events.append(_ev("rewrite", "model unavailable: using the question as written"))
        if s.query_expansion or state.get("loops", 0) > 0:
            try:
                comp = ctx.router.generate(Prompt("Give up to 2 short paraphrases of the question as a JSON list of strings.",
                                                  standalone, "expand", {"question": standalone}), p.key_id)
                parsed = json.loads(comp.text)
                queries = [x for x in parsed if isinstance(x, str)][:3] if isinstance(parsed, list) else []
                usage = _usage({"usage": usage}, comp)
                events.append(_ev("rewrite", f"expanded into {len(queries)} extra query(ies)"))
            except (AllProvidersFailed, ValueError):
                events.append(_ev("rewrite", "expansion unavailable"))
        out = {"standalone": standalone, "queries": queries, "events": events or [_ev("rewrite", "no change")]}
        if usage is not None:
            out["usage"] = usage
        return out

    def retrieve(state):
        p = state["principal"]
        with ctx.tracer.span("retrieve", kind="retrieval", input=state["standalone"]) as sp:
            hits = ctx.retriever.search(p, state["standalone"], k=state.get("k"), extra_queries=state.get("queries") or [])
            sp.set(output=[{"doc_id": h.doc_id, "text": h.text[:400], "score": round(h.score, 4)} for h in hits])
        top = hits[0].support if hits else 0.0
        return {"hits": hits, "events": [_ev("retrieve", f"{len(hits)} passage(s), best support {top:.2f}")]}

    def grade(state):
        hits, loops = state.get("hits") or [], state.get("loops", 0)
        top = max((h.support for h in hits), default=0.0)
        if hits and top >= s.min_support:
            return {"grade": "ok", "events": [_ev("grade", f"evidence good enough (support {top:.2f} >= {s.min_support})")]}
        if loops < s.max_retrieval_loops:
            ctx.count("erag_retrieval_retry_total")
            return {"grade": "retry", "loops": loops + 1,
                    "events": [_ev("grade", f"weak evidence (support {top:.2f}): rewriting the query and trying again")]}
        return {"grade": "refuse", "events": [_ev("grade", f"still weak (support {top:.2f}): will say it is not in the documents")]}

    def refuse(state):
        reason = "no_results" if not state.get("hits") else "insufficient_support"
        ctx.count("erag_refusals_total", reason=reason)
        return {"answer_text": REFUSAL, "refused": True, "refusal_reason": reason, "citations": [],
                "events": [_ev("refuse", reason)]}

    def generate(state):
        p, hits, flags = state["principal"], state["hits"], dict(state.get("flags") or {})
        prompt, removed = build_prompt(state["standalone"], hits, state.get("history") or [], ctx.canary)
        if removed:
            flags["context_sanitized"] = removed
            ctx.count("erag_context_sanitized_total")
        events = []
        with ctx.tracer.span("generate", kind="llm", input={"question": state["standalone"], "passages": len(hits)}) as sp:
            try:
                comp = ctx.router.generate(prompt, p.key_id)
                sp.set(model=comp.model, tokens_in=comp.tokens_in, tokens_out=comp.tokens_out, output=comp.text[:500])
                events.append(_ev("generate", f"{comp.provider}/{comp.model}, {comp.tokens_in}+{comp.tokens_out} tokens"))
                usage = _usage(state, comp)
                text, leaked = guard_output(comp.text, ctx.canary)
                if leaked:
                    flags["canary_leak"] = True
                    ctx.count("erag_blocked_total", reason="canary_leak")
            except AllProvidersFailed as exc:
                flags["degraded"] = True
                ctx.count("erag_degraded_total")
                text = FakeLLM._answer(prompt)                                   # extractive: needs no model
                usage = dict(state.get("usage") or {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "llm_calls": 0})
                usage["model"] = "extractive-fallback"
                events.append(_ev("generate", f"all models failed ({len(exc.attempts)} attempts): degraded to an extractive answer"))
                sp.set(output=text[:500])
        text = clean_citations(text, len(hits))
        return {"answer_text": text, "flags": flags, "usage": usage, "events": events}

    def verify(state):
        v = verify_answer(state["answer_text"], state["hits"])
        detail = ("grounded" if v["ok"] else "NOT grounded") + (
            f" (faithfulness {v['faithfulness']:.2f})" if v["faithfulness"] is not None else " (refusal: nothing to check)")
        return {"verify": v, "events": [_ev("verify", detail)]}

    def after_verify(state):
        return "ok" if state["verify"]["ok"] else "bad"

    def extractive_fallback(state):
        flags = dict(state.get("flags") or {})
        flags["fallback_extractive"] = True
        ctx.count("erag_fallback_extractive_total")
        prompt, _ = build_prompt(state["standalone"], state["hits"], [], ctx.canary)
        return {"answer_text": FakeLLM._answer(prompt), "flags": flags,
                "events": [_ev("extractive_fallback", "replaced an ungrounded answer with quoted passages")]}

    def finalize(state):
        text, hits = state.get("answer_text", ""), state.get("hits") or []
        citations = state.get("citations")
        if citations is None or not state.get("cached"):
            citations = [{"n": n, "doc_id": hits[n - 1].doc_id, "title": hits[n - 1].title,
                          "heading": hits[n - 1].heading, "score": round(hits[n - 1].score, 4)}
                         for n in cited_numbers(text, len(hits))] if not state.get("refused") else []
        flags = state.get("flags") or {}
        storable = (not state.get("refused") and not state.get("cached") and state.get("use_cache", True)
                    and s.cache_ttl_s > 0 and not state.get("history") and not flags.get("degraded")
                    and not flags.get("fallback_extractive") and not flags.get("canary_leak"))
        events = []
        if storable:
            p, version, route = _scope(state)
            value = {"text": text, "citations": citations, "hits": [_hit_to_dict(h) for h in hits]}
            q = state["question"]
            ctx.exact.put(cache_key(p.tenant_id, p.groups_key, q, version, route, s.prompt_version), value)
            if s.semantic_cache:
                ctx.semantic.put(SemanticCache.scope(p.tenant_id, p.groups_key, version, route, s.prompt_version), q,
                                 ctx.embedder.embed([q], "query")[0], value)
            events.append(_ev("finalize", "stored in the cache"))
        else:
            events.append(_ev("finalize", "done"))
        return {"citations": citations, "events": events}

    spec = GraphSpec(entry="guard")
    spec.node("guard", guard).node("cache_lookup", cache_lookup).node("rewrite", rewrite).node("retrieve", retrieve)
    spec.node("grade", grade).node("refuse", refuse).node("generate", generate).node("verify", verify)
    spec.node("extractive_fallback", extractive_fallback).node("finalize", finalize)
    spec.branch("guard", after_guard, {"ok": "cache_lookup", "blocked": "finalize"})
    spec.branch("cache_lookup", after_cache, {"hit": "finalize", "miss": "rewrite"})
    spec.edge("rewrite", "retrieve").edge("retrieve", "grade")
    spec.branch("grade", lambda st: st["grade"], {"ok": "generate", "retry": "rewrite", "refuse": "refuse"})
    spec.edge("refuse", "finalize").edge("generate", "verify")
    spec.branch("verify", after_verify, {"ok": "finalize", "bad": "extractive_fallback"})
    spec.edge("extractive_fallback", "finalize")
    spec.branch("finalize", lambda st: "end", {"end": END})
    return spec
