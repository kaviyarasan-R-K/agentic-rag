"""RagApp: the one object the API, the CLI, the UI and the MCP server all use.

It wires the parts together and owns the cross-cutting rules, so no entry point can forget one:
  rate limit -> token/cost budget -> input cleaning -> graph (guard, cache, retrieve, generate, verify) -> usage record ->
  conversation memory -> metrics -> trace. Role checks (viewer / editor / admin) happen here, not in the web layer.
"""
import logging
import time

from .config import Settings
from .embed import make_embedder
from .generate import REFUSAL
from .graph import SimpleGraph
from .graph.rag_graph import RagContext, build_rag_spec
from .ingest import SourceDoc, ingest_documents, load_directory, reembed_all
from .memory import Memory
from .models import Answer, Blocked, Principal
from .integrations.bridges import BridgedTracer
from .observability import MultiSink, Tracer, build_bridges, build_sinks
from .prom import Metrics
from .retrieve import Retriever
from .router import build_router
from .redact import redact_text
from .security import (Budget, RateLimiter, authenticate, bootstrap, clean_question, generate_key, require)
from .store import open_store

log = logging.getLogger("erag")


class RagApp:
    def __init__(self, settings: Settings | None = None, store=None, embedder=None, router=None, tracer=None,
                 metrics=None, reranker=None):
        self.settings = s = settings or Settings.from_env()
        self.store = store or open_store(s)
        self.store.init_schema()
        self.metrics = metrics or Metrics()
        self._describe_metrics()
        self.embedder = embedder or make_embedder(s)
        self.router = router or build_router(s, observer=lambda event, provider: self.metrics.inc(
            "erag_llm_events_total", event=event, provider=provider))
        sinks = build_sinks(s)
        bridges = build_bridges(s)
        self.tracer = tracer or BridgedTracer(MultiSink(sinks) if sinks else None, bridges, env=s.env_name,
                                              release=s.release, enabled=bool(sinks or bridges))
        self.retriever = Retriever(self.store, self.embedder, s, reranker=reranker, metrics=self.metrics)
        self.ctx = RagContext(s, self.store, self.embedder, self.retriever, self.router, tracer=self.tracer,
                              metrics=self.metrics)
        spec = build_rag_spec(self.ctx)
        if s.graph_engine == "langgraph":
            from .graph.lg import LangGraphRunner

            self.engine = LangGraphRunner(spec)
        else:
            self.engine = SimpleGraph(spec)
        self.memory = Memory(self.store, window=6)
        self.limiter = RateLimiter(s.rate_burst, s.rate_per_sec)
        self.budget = Budget(self.store, s.daily_token_budget, s.daily_cost_budget_usd)
        self.tenant_id = bootstrap(self.store, s.bootstrap_admin_key, s.tenant_name, s.admin_groups) \
            or self.store.create_tenant(s.tenant_name)

    # ------------------------------------------------------------------ plumbing
    def _describe_metrics(self):
        m = self.metrics
        for name, text in {
            "erag_requests_total": "Requests by route and outcome",
            "erag_request_seconds": "End-to-end latency by route",
            "erag_tokens_total": "Model tokens by direction",
            "erag_cost_usd_total": "Estimated model spend in USD",
            "erag_cache_total": "Cache lookups by result (exact, semantic, miss)",
            "erag_refusals_total": "Answers refused as 'not in the documents'",
            "erag_blocked_total": "Requests stopped by a guard",
            "erag_degraded_total": "Answers produced without a model because every provider failed",
            "erag_llm_events_total": "Model router events (success, failure, fallback, open circuit)",
            "erag_retrieve_seconds": "Retrieval latency",
            "erag_retrieval_retry_total": "Corrective retrieval retries",
            "erag_fallback_extractive_total": "Ungrounded answers replaced by quotes",
            "erag_context_sanitized_total": "Retrieved passages that contained instruction-like text",
        }.items():
            m.describe(name, text)

    def authenticate(self, header):
        return authenticate(self.store, header)

    def _admit(self, principal: Principal):
        self.limiter.check(principal.key_id)
        self.budget.check(principal)

    def _prepare(self, question: str):
        """Clean the question and remove personal data BEFORE anything stores, traces or sends it anywhere.
        Returns (question, personal_data_found)."""
        q = clean_question(question, self.settings.max_question_chars)
        if self.settings.redact_pii:
            safe = redact_text(q)
            return safe, safe != q
        return q, False

    def _outcome(self, route, started, outcome):
        self.metrics.inc("erag_requests_total", route=route, outcome=outcome)
        self.metrics.observe("erag_request_seconds", time.perf_counter() - started, route=route)

    def _bill(self, principal, usage):
        tokens = usage.get("tokens_in", 0) + usage.get("tokens_out", 0)
        cost = usage.get("cost_usd", 0.0)
        if tokens or cost:
            self.store.add_usage(principal.tenant_id, principal.key_id, tokens, cost)
            self.metrics.inc("erag_tokens_total", usage.get("tokens_in", 0), direction="in")
            self.metrics.inc("erag_tokens_total", usage.get("tokens_out", 0), direction="out")
            self.metrics.inc("erag_cost_usd_total", cost)

    # ------------------------------------------------------------------ chat
    def chat(self, principal: Principal, question: str, conversation_id: str | None = None, top_k: int | None = None,
             use_cache: bool = True) -> Answer:
        started = time.perf_counter()
        self._admit(principal)
        q, pii = self._prepare(question)
        conv = self.memory.open(principal, conversation_id)
        history = self.memory.history(principal, conv)
        with self.tracer.trace("chat", user_id=principal.key_id, session_id=conv, input=q, tags=["rag"]) as trace:
            state = self.engine.run({"question": q, "principal": principal, "history": history, "use_cache": use_cache,
                                     "k": top_k, "flags": {"pii_redacted": True} if pii else {},
                                     "events": [], "loops": 0})
            answer = self._to_answer(state, started, conv)
            trace.set(output=answer.text, metadata={"refused": answer.refused, "cached": answer.cached,
                                                    "flags": answer.flags, "steps": state.get("steps")})
            answer.trace_id = trace.id
        self._bill(principal, state.get("usage") or {})
        answer.message_id = self.memory.record(principal, conv, q, answer.text,
                                               {"refused": answer.refused, "citations": answer.citations})
        if answer.flags.get("injection_blocked"):
            self.store.add_audit(principal.tenant_id, principal.key_id, "chat_blocked", "prompt injection suspected")
        self._outcome("chat", started, "refused" if answer.refused else ("cached" if answer.cached else "ok"))
        return answer

    def _to_answer(self, state, started, conversation_id) -> Answer:
        usage = state.get("usage") or {}
        return Answer(text=state.get("answer_text", REFUSAL), hits=state.get("hits") or [],
                      citations=state.get("citations") or [], refused=bool(state.get("refused")),
                      refusal_reason=state.get("refusal_reason"), cached=state.get("cached", ""),
                      model=usage.get("model", ""), latency_ms=(time.perf_counter() - started) * 1000,
                      tokens_in=usage.get("tokens_in", 0), tokens_out=usage.get("tokens_out", 0),
                      cost_usd=usage.get("cost_usd", 0.0), flags=state.get("flags") or {},
                      events=state.get("events") or [], conversation_id=conversation_id)

    # ------------------------------------------------------------------ search, agents
    def search(self, principal: Principal, query: str, k: int = 5, mode: str = "hybrid"):
        self._admit(principal)
        return self.retriever.search(principal, self._prepare(query)[0], k=k, mode=mode)

    def agent(self, principal: Principal, question: str, max_steps: int | None = None, planner=None):
        from .agents.react import Agent, HeuristicPlanner, LLMPlanner

        started = time.perf_counter()
        self._admit(principal)
        q, _ = self._prepare(question)
        if planner is None:
            planner = HeuristicPlanner() if self.settings.llm_names == ["fake"] else LLMPlanner(self.router, principal.key_id)
        agent = Agent(self, planner, max_steps or self.settings.agent_max_steps)
        with self.tracer.trace("agent", user_id=principal.key_id, input=q, tags=["agent"]) as trace:
            result = agent.run(principal, q)
            trace.set(output=result.answer, metadata={"steps": len(result.steps), "stopped": result.stopped})
            result.trace_id = trace.id
        self._bill(principal, {"tokens_in": result.tokens_in, "tokens_out": result.tokens_out, "cost_usd": result.cost_usd})
        self._outcome("agent", started, result.stopped)
        return result

    def research(self, principal: Principal, question: str):
        from .agents.multi import MultiAgent

        started = time.perf_counter()
        self._admit(principal)
        q, _ = self._prepare(question)
        with self.tracer.trace("research", user_id=principal.key_id, input=q, tags=["multi-agent"]) as trace:
            result = MultiAgent(self).run(principal, q)
            trace.set(output=result.answer, metadata={"sub_questions": len(result.findings), "verdict": result.verdict})
            result.trace_id = trace.id
        self._bill(principal, {"tokens_in": result.tokens_in, "tokens_out": result.tokens_out, "cost_usd": result.cost_usd})
        self._outcome("research", started, result.verdict)
        return result

    # ------------------------------------------------------------------ documents
    def ingest(self, principal: Principal, docs: list[SourceDoc], prune: bool = False):
        require(principal, "editor")
        report = ingest_documents(self.store, principal.tenant_id, docs, self.embedder, self.settings, prune=prune)
        self.store.add_audit(principal.tenant_id, principal.key_id, "ingest", report.summary())
        return report

    def ingest_directory(self, principal: Principal, directory: str | None = None, prune: bool = False):
        docs, skipped = load_directory(directory or self.settings.docs_dir)
        report = self.ingest(principal, docs, prune)
        report.skipped = skipped + report.skipped
        return report

    def delete_document(self, principal: Principal, source: str) -> bool:
        require(principal, "editor")
        ok = self.store.delete_document(principal.tenant_id, source)
        if ok:
            self.store.add_audit(principal.tenant_id, principal.key_id, "delete_document", source)
        return ok

    def list_documents(self, principal: Principal):
        return self.store.list_documents(principal.tenant_id, list(principal.groups))

    def read_document(self, principal: Principal, source: str):
        return self.store.read_document(principal.tenant_id, list(principal.groups), source)

    def reembed(self, principal: Principal) -> int:
        require(principal, "admin")
        return reembed_all(self.store, principal.tenant_id, self.embedder)

    # ------------------------------------------------------------------ feedback, keys, admin
    def feedback(self, principal: Principal, message_id: str, rating: int, comment: str | None = None) -> bool:
        return self.store.add_feedback(principal.tenant_id, principal.key_id, message_id, rating, comment)

    def create_key(self, principal: Principal, role: str, groups: list, label: str = ""):
        require(principal, "admin")
        plain, prefix, digest = generate_key()
        key_id = self.store.add_api_key(principal.tenant_id, digest, prefix, role, groups, label)
        self.store.add_audit(principal.tenant_id, principal.key_id, "create_key", f"{role} {prefix} groups={groups}")
        return key_id, plain

    def list_keys(self, principal: Principal):
        require(principal, "admin")
        return self.store.list_keys(principal.tenant_id)

    def revoke_key(self, principal: Principal, key_id: str) -> bool:
        require(principal, "admin")
        ok = self.store.revoke_api_key(principal.tenant_id, key_id)
        if ok:
            self.store.add_audit(principal.tenant_id, principal.key_id, "revoke_key", key_id)
        return ok

    def audit(self, principal: Principal, limit: int = 50):
        require(principal, "admin")
        return self.store.recent_audit(principal.tenant_id, limit)

    def stats(self, principal: Principal) -> dict:
        require(principal, "admin")
        out = self.store.stats(principal.tenant_id)
        out.update(cache_exact_hits=self.ctx.exact.hits, cache_semantic_hits=self.ctx.semantic.hits,
                   embedder=self.embedder.name, corpus_version=self.store.corpus_version(principal.tenant_id))
        return out

    def maintenance(self) -> dict:
        """Run from a scheduler: retention for conversations, usage and audit rows."""
        return self.store.purge_before(time.time() - self.settings.retention_days * 86400)

    def ready(self) -> bool:
        return self.store.ping()

    def close(self):
        self.tracer.flush(2.0)
        for bridge in getattr(self.tracer, "bridges", []):
            try:
                bridge.flush()
            except Exception:                                   # noqa: BLE001
                pass
        self.store.close()

    # helper for demos and tests: a principal for a freshly minted key
    def make_principal(self, role="viewer", groups=(), label="", admin: Principal | None = None):
        admin = admin or self.admin_principal()
        key_id, plain = self.create_key(admin, role, list(groups), label)
        return Principal(admin.tenant_id, key_id, role, tuple(sorted(groups)), label), plain

    def admin_principal(self) -> Principal:
        row = self.store.list_keys(self.tenant_id)
        admin = next((k for k in row if k["role"] == "admin" and not k["revoked_at"]), None)
        if admin is None:
            plain, prefix, digest = generate_key()
            kid = self.store.add_api_key(self.tenant_id, digest, prefix, "admin", [], "local-admin")
            return Principal(self.tenant_id, kid, "admin", (), "local-admin")
        return Principal(self.tenant_id, admin["id"], "admin", tuple(admin["groups"]), admin["label"])
