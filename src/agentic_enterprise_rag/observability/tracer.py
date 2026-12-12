
import contextvars
import functools
import logging
import queue
import threading
import time

from ..pricing import cost_usd
from ..util import new_id

log = logging.getLogger("erag.sdk")
_trace_var: contextvars.ContextVar = contextvars.ContextVar("erag_trace", default=None)
_span_var: contextvars.ContextVar = contextvars.ContextVar("erag_span", default=None)


class _Span:
    def __init__(self, trace, name, kind, parent_id, clock, fields):
        self.trace, self.clock = trace, clock
        self.data = {"id": new_id(), "parent_id": parent_id, "kind": kind, "name": name, "input": None,
                     "output": None, "model": None, "tokens_in": 0, "tokens_out": 0, "cost_usd": None,
                     "status": "ok", "error": None, "metadata": {}, "start_ts": clock(), "end_ts": None}
        self.data.update(fields)
        self._tokens = []

    def set(self, **fields):
        """Attach input / output / model / tokens_in / tokens_out / cost_usd / metadata to this span."""
        for k, v in fields.items():
            if k == "metadata":
                self.data["metadata"].update(v or {})
            else:
                self.data[k] = v
        return self

    def __enter__(self):
        self._token = _span_var.set(self.data["id"])
        return self

    def __exit__(self, exc_type, exc, tb):
        _span_var.reset(self._token)
        self.data["end_ts"] = self.clock()
        if exc_type is not None:
            self.data["status"], self.data["error"] = "error", f"{exc_type.__name__}: {exc}"[:2000]
        if self.data["cost_usd"] is None:
            self.data["cost_usd"] = cost_usd(self.data["model"], self.data["tokens_in"], self.data["tokens_out"])
        self.trace.spans.append(self.data)
        return False                                  # never swallow the application's exception


class _NoopSpan:
    """Returned when there is no active trace: the app keeps working, nothing is recorded."""
    def set(self, **fields):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Trace:
    def __init__(self, tracer, name, fields):
        self.tracer, self.spans = tracer, []
        self.data = {"id": new_id(), "name": name, "user_id": None, "session_id": None, "env": tracer.env,
                     "release": tracer.release, "input": None, "output": None, "status": "ok", "error": None,
                     "tags": [], "metadata": dict(tracer.default_metadata), "start_ts": tracer.clock(), "end_ts": None}
        self.data.update(fields)

    def set(self, **fields):
        for k, v in fields.items():
            if k == "metadata":
                self.data["metadata"].update(v or {})
            else:
                self.data[k] = v
        return self

    @property
    def id(self):
        return self.data["id"]

    def __enter__(self):
        self._token = _trace_var.set(self)
        self._span_token = _span_var.set(None)
        return self

    def __exit__(self, exc_type, exc, tb):
        _trace_var.reset(self._token)
        _span_var.reset(self._span_token)
        self.data["end_ts"] = self.tracer.clock()
        if exc_type is not None:
            self.data["status"], self.data["error"] = "error", f"{exc_type.__name__}: {exc}"[:2000]
        self.tracer._emit({**self.data, "spans": self.spans})
        return False


class Tracer:
    def __init__(self, sink, env: str = "prod", release: str = "", default_metadata: dict | None = None,
                 clock=time.time, enabled: bool = True):
        self.sink, self.env, self.release = sink, env, release
        self.default_metadata, self.clock, self.enabled = default_metadata or {}, clock, enabled
        self.errors = 0

    def trace(self, name: str, **fields):
        return _Trace(self, name, fields)

    def span(self, name: str, kind: str = "other", **fields):
        trace = _trace_var.get()
        if trace is None or not self.enabled:
            return _NoopSpan()
        return _Span(trace, name, kind, _span_var.get(), self.clock, fields)

    def current_trace_id(self):
        trace = _trace_var.get()
        return trace.id if trace else None

    def observe(self, name: str | None = None, kind: str = "other", capture_io: bool = True):
        """Decorator. Inside a trace it records a span; outside, it records a one-span trace."""
        def deco(fn):
            label = name or fn.__name__

            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                if _trace_var.get() is None:
                    with self.trace(label, input=_io(args, kwargs) if capture_io else None) as t:
                        with self.span(label, kind=kind, input=_io(args, kwargs) if capture_io else None) as s:
                            result = fn(*args, **kwargs)
                            if capture_io:
                                s.set(output=result)
                                t.set(output=result)
                            return result
                with self.span(label, kind=kind, input=_io(args, kwargs) if capture_io else None) as s:
                    result = fn(*args, **kwargs)
                    if capture_io:
                        s.set(output=result)
                    return result
            return wrapper
        return deco

    def _emit(self, trace_dict: dict):
        if not self.enabled or self.sink is None:
            return
        try:
            self.sink.emit(trace_dict)
        except Exception:                              # noqa: BLE001  observability must not break the app
            self.errors += 1
            log.exception("erag: sink failed; trace dropped")

    def flush(self, timeout: float = 5.0):
        if hasattr(self.sink, "flush"):
            self.sink.flush(timeout)


def _io(args, kwargs):
    if kwargs or len(args) != 1:
        return {"args": list(args), "kwargs": kwargs}
    return args[0]


class MemorySink:
    """Keeps traces in a list. Used in tests and notebooks."""
    def __init__(self):
        self.traces = []

    def emit(self, trace):
        self.traces.append(trace)


class StoreSink:
    """Writes straight into the platform's service (for an app that embeds EvalOps in the same process)."""
    def __init__(self, service, project_id):
        self.service, self.project_id = service, project_id

    def emit(self, trace):
        self.service.ingest(self.project_id, {"traces": [trace]})


class HttpSink:
    """Batches traces on a background thread and POSTs them to the EvalOps API.

    On a cold-starting free host the first POST can take a minute, so the timeout is generous and failed
    batches are retried with backoff; meanwhile the app is never blocked. If the queue is full we drop and count."""

    def __init__(self, base_url: str, api_key: str, batch_size: int = 20, flush_interval: float = 2.0,
                 queue_size: int = 1000, timeout: float = 15.0, max_retries: int = 3, backoff: float = 1.0,
                 sleep=time.sleep, post=None):
        self.url = base_url.rstrip("/") + "/v1/ingest"
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.batch_size, self.flush_interval = batch_size, flush_interval
        self.timeout, self.max_retries, self.backoff, self._sleep = timeout, max_retries, backoff, sleep
        self._post = post
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self.sent = self.dropped = self.failed = 0
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = threading.Thread(target=self._loop, name="erag-sink", daemon=True)
        self._thread.start()

    def emit(self, trace):
        try:
            self._q.put_nowait(trace)
            self._idle.clear()
        except queue.Full:
            self.dropped += 1

    def _loop(self):
        while not self._stop.is_set() or not self._q.empty():
            batch = []
            try:
                batch.append(self._q.get(timeout=self.flush_interval))
                while len(batch) < self.batch_size:
                    batch.append(self._q.get_nowait())
            except queue.Empty:
                pass
            if batch:
                self._send(batch)
            if self._q.empty():
                self._idle.set()

    def _send(self, batch):
        import requests

        post = self._post or requests.post
        for attempt in range(self.max_retries + 1):
            try:
                resp = post(self.url, json={"traces": batch}, headers=self.headers, timeout=self.timeout)
                code = resp.status_code
                if code < 300:
                    self.sent += len(batch)
                    return
                if code < 500 and code != 429:         # our payload is wrong: retrying cannot help
                    self.failed += len(batch)
                    log.warning("erag: batch rejected with HTTP %s: %s", code, getattr(resp, "text", "")[:200])
                    return
            except Exception:                           # noqa: BLE001 network trouble: retry
                pass
            if attempt < self.max_retries:
                self._sleep(self.backoff * (2 ** attempt))
        self.failed += len(batch)

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._q.empty() and self._idle.is_set():
                return True
            time.sleep(0.02)
        return False

    def close(self, timeout: float = 5.0):
        self.flush(timeout)
        self._stop.set()
