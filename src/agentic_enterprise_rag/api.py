"""The HTTP API (FastAPI + Pydantic). NOT RUN by the author: FastAPI is not installed in the build sandbox.

What IS tested: every behaviour behind these handlers lives in service.py, the graph, the store and security modules, which have
tests. The handlers are deliberately thin (authenticate, call ONE service method, translate errors to HTTP status codes). What is
NOT verified: the FastAPI wiring itself (imports, dependency injection, lifespan, SSE streaming). Run `erag serve` and open /docs.
tests/test_files.py checks by reading this file that every route except the health checks and /metrics requires an API key.
"""
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from . import __version__
from .config import Settings
from .ingest import SourceDoc
from .models import (AgentRequest, Answer, Blocked, ChatRequest, ChatResponse, CitationOut, ContextOut, DocumentIn,
                     FeedbackIn, IngestRequest, KeyCreate, Principal, ResearchRequest, SearchRequest)
from .observability.logging_setup import setup_logging
from .service import RagApp

log = logging.getLogger("erag.api")


def to_chat_response(ans: Answer) -> ChatResponse:
    return ChatResponse(
        answer=ans.text, citations=[CitationOut(**c) for c in ans.citations],
        contexts=[ContextOut(doc_id=h.doc_id, text=h.text) for h in ans.hits], refused=ans.refused,
        refusal_reason=ans.refusal_reason, cached=ans.cached, model=ans.model, latency_ms=round(ans.latency_ms, 1),
        tokens_in=ans.tokens_in, tokens_out=ans.tokens_out, cost_usd=ans.cost_usd, conversation_id=ans.conversation_id,
        message_id=ans.message_id, trace_id=ans.trace_id, flags=ans.flags)


def create_app(settings: Settings | None = None, rag: RagApp | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    setup_logging(settings.log_json)
    rag = rag or RagApp(settings)
    stop = threading.Event()

    def maintenance_loop():
        while not stop.wait(3600):                      # hourly retention; sleeps with the instance on free hosting
            try:
                rag.maintenance()
            except Exception:                           # noqa: BLE001
                log.exception("maintenance failed")

    @asynccontextmanager
    async def lifespan(app):
        threading.Thread(target=maintenance_loop, name="maintenance", daemon=True).start()
        yield
        stop.set()
        rag.close()

    app = FastAPI(title="Enterprise RAG", version=__version__, lifespan=lifespan)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"])

    @app.middleware("http")
    async def guard_requests(request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_body_bytes:
            return JSONResponse({"error": "request body too large"}, status_code=413)
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        log.info("%s %s %s %.0fms id=%s", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - started) * 1000, request_id)
        return response

    @app.exception_handler(Blocked)
    async def _blocked(request, exc: Blocked):
        headers = {"Retry-After": str(int(exc.retry_after) + 1)} if exc.retry_after else None
        return JSONResponse({"error": exc.reason}, status_code=exc.http_status, headers=headers)

    @app.exception_handler(Exception)
    async def _unexpected(request, exc):
        log.exception("unhandled error on %s", request.url.path)       # details go to the log, never to the client
        return JSONResponse({"error": "internal error"}, status_code=500)

    def principal(authorization: str | None = Header(default=None)) -> Principal:
        found = rag.authenticate(authorization)
        if found is None:
            raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
        return found

    # ---- operations (no key): liveness, readiness, metrics ------------------------------------
    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz():
        if not rag.ready():
            return JSONResponse({"status": "database unavailable"}, status_code=503)
        return {"status": "ready", "embedder": rag.embedder.name}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(authorization: str | None = Header(default=None)):
        if settings.metrics_token and authorization != f"Bearer {settings.metrics_token}":
            raise HTTPException(401, "metrics token required")
        return rag.metrics.render()

    # ---- asking -------------------------------------------------------------------------------
    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, p: Principal = Depends(principal)):
        return to_chat_response(rag.chat(p, req.question, req.conversation_id, req.top_k, req.use_cache))

    @app.post("/v1/chat/stream")
    def chat_stream(req: ChatRequest, p: Principal = Depends(principal)):
        """Server-Sent Events. NOTE: the full answer is produced first and then streamed word by word (provider-side token
        streaming is not wired): users see text appear progressively, but time-to-first-token equals total latency."""
        ans = rag.chat(p, req.question, req.conversation_id, req.top_k, req.use_cache)
        meta = to_chat_response(ans).model_dump()
        text = meta.pop("answer")

        def events():
            yield f"event: meta\ndata: {json.dumps(meta)}\n\n"
            for word in text.split(" "):
                yield f"event: token\ndata: {json.dumps(word + ' ')}\n\n"
            yield "event: done\ndata: {}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/v1/search")
    def search(req: SearchRequest, p: Principal = Depends(principal)):
        hits = rag.search(p, req.query, req.top_k, req.mode)
        return {"results": [{"doc_id": h.doc_id, "title": h.title, "heading": h.heading, "text": h.text,
                             "score": round(h.score, 4), "rank": h.rank} for h in hits]}

    @app.post("/v1/agent")
    def agent(req: AgentRequest, p: Principal = Depends(principal)):
        r = rag.agent(p, req.question, req.max_steps)
        return {"answer": r.answer, "stopped": r.stopped, "citations": r.citations, "flags": r.flags, "trace_id": r.trace_id,
                "steps": [{"n": s.n, "thought": s.thought, "tool": s.tool, "args": s.args,
                           "observation": s.observation[:500], "error": s.error} for s in r.steps]}

    @app.post("/v1/research")
    def research(req: ResearchRequest, p: Principal = Depends(principal)):
        r = rag.research(p, req.question)
        return {"answer": r.answer, "verdict": r.verdict, "citations": r.citations, "events": r.events, "trace_id": r.trace_id,
                "findings": [{"question": f.question, "answer": f.answer, "refused": f.refused} for f in r.findings]}

    # ---- documents ----------------------------------------------------------------------------
    @app.post("/v1/documents")
    def add_documents(req: IngestRequest, p: Principal = Depends(principal)):
        docs = [SourceDoc(d.source, d.text, d.title, d.access) for d in req.documents]
        report = rag.ingest(p, docs, req.prune)
        return {"summary": report.summary(), "new": report.docs_new, "updated": report.docs_updated,
                "unchanged": report.docs_unchanged, "removed": report.docs_removed, "skipped": report.skipped}

    @app.get("/v1/documents")
    def list_documents(p: Principal = Depends(principal)):
        return {"documents": [{"source": d["source"], "title": d["title"], "chunks": d["chunks"], "version": d["version"],
                               "access": d["groups"] or ["public"]} for d in rag.list_documents(p)]}

    @app.get("/v1/documents/{source:path}")
    def read_document(source: str, p: Principal = Depends(principal)):
        doc = rag.read_document(p, source)
        if doc is None:
            raise HTTPException(404, "no such document")         # identical for 'missing' and 'not allowed'
        return doc

    @app.delete("/v1/documents/{source:path}")
    def delete_document(source: str, p: Principal = Depends(principal)):
        if not rag.delete_document(p, source):
            raise HTTPException(404, "no such document")
        return {"deleted": source}

    @app.post("/v1/feedback")
    def feedback(req: FeedbackIn, p: Principal = Depends(principal)):
        if not rag.feedback(p, req.message_id, req.rating, req.comment):
            raise HTTPException(404, "no such answer")
        return {"status": "recorded"}

    # ---- administration (admin keys) ----------------------------------------------------------
    @app.post("/v1/keys")
    def create_key(req: KeyCreate, p: Principal = Depends(principal)):
        key_id, plain = rag.create_key(p, req.role, req.groups, req.label)
        return {"id": key_id, "key": plain, "note": "shown once; only its hash is stored"}

    @app.get("/v1/keys")
    def list_keys(p: Principal = Depends(principal)):
        return {"keys": rag.list_keys(p)}

    @app.delete("/v1/keys/{key_id}")
    def revoke_key(key_id: str, p: Principal = Depends(principal)):
        if not rag.revoke_key(p, key_id):
            raise HTTPException(404, "no such key")
        return {"revoked": key_id}

    @app.get("/v1/audit")
    def audit(limit: int = 50, p: Principal = Depends(principal)):
        return {"events": rag.audit(p, min(max(limit, 1), 500))}

    @app.get("/v1/stats")
    def stats(p: Principal = Depends(principal)):
        return rag.stats(p)

    @app.post("/v1/admin/reembed")
    def reembed(p: Principal = Depends(principal)):
        return {"re_embedded": rag.reembed(p)}

    return app


def app_factory() -> FastAPI:
    """Entry point for uvicorn: `uvicorn erag.api:app_factory --factory`."""
    return create_app()
