
import logging

from ..observability.tracer import Tracer

log = logging.getLogger("erag.bridge")


class _Mirrored:
    """Wraps our own trace/span object and mirrors enter / set / exit to every bridge handle."""

    def __init__(self, inner, handles):
        self.inner, self._handles, self._open = inner, handles, []

    def __enter__(self):
        self.inner.__enter__()
        for handle in self._handles:
            try:
                handle.__enter__()
                self._open.append(handle)
            except Exception:                                  # noqa: BLE001
                log.exception("bridge %s failed to open; disabled for this span", type(handle).__name__)
        return self

    def set(self, **fields):
        self.inner.set(**fields)
        for handle in self._open:
            try:
                handle.update(fields)
            except Exception:                                  # noqa: BLE001
                log.exception("bridge %s failed to update", type(handle).__name__)
        return self

    @property
    def id(self):
        return self.inner.id

    def __exit__(self, exc_type, exc, tb):
        for handle in reversed(self._open):
            try:
                handle.__exit__(exc_type, exc, tb)
            except Exception:                                  # noqa: BLE001
                log.exception("bridge %s failed to close", type(handle).__name__)
        return self.inner.__exit__(exc_type, exc, tb)


class BridgedTracer(Tracer):
    def __init__(self, sink, bridges, **kwargs):
        super().__init__(sink, **kwargs)
        self.bridges = list(bridges)

    def _handles(self, kind, name, fields, is_trace):
        out = []
        for bridge in self.bridges:
            try:
                out.append(bridge.open_trace(name, fields) if is_trace else bridge.open_span(name, kind, fields))
            except Exception:                                  # noqa: BLE001
                log.exception("bridge %s failed to create a handle", type(bridge).__name__)
        return out

    def trace(self, name, **fields):
        return _Mirrored(super().trace(name, **fields), self._handles("trace", name, fields, True))

    def span(self, name, kind="other", **fields):
        inner = super().span(name, kind, **fields)
        if not self.enabled or not hasattr(inner, "data"):          # no active trace: a no-op span, nothing to mirror
            return inner
        return _Mirrored(inner, self._handles(kind, name, fields, False))


class _LangfuseHandle:
    def __init__(self, lf, propagate, as_type, name, fields, user_id=None, session_id=None):
        self.lf, self.propagate, self.as_type, self.name, self.fields = lf, propagate, as_type, name, fields
        self.user_id, self.session_id = user_id, session_id
        self._stack = []

    def __enter__(self):
        if self.user_id or self.session_id:
            cm = self.propagate(user_id=self.user_id, session_id=self.session_id)
            cm.__enter__()
            self._stack.append(cm)
        cm = self.lf.start_as_current_observation(as_type=self.as_type, name=self.name, input=self.fields.get("input"))
        self.obs = cm.__enter__()
        self._stack.append(cm)

    def update(self, fields):
        kwargs = {}
        if "output" in fields:
            kwargs["output"] = fields["output"]
        if fields.get("metadata"):
            kwargs["metadata"] = fields["metadata"]
        if fields.get("model"):
            kwargs["model"] = fields["model"]
        if fields.get("tokens_in") or fields.get("tokens_out"):
            kwargs["usage_details"] = {"input": fields.get("tokens_in", 0), "output": fields.get("tokens_out", 0)}
        if kwargs:
            self.obs.update(**kwargs)

    def __exit__(self, *exc):
        for cm in reversed(self._stack):
            cm.__exit__(*exc)


class LangfuseBridge:

    AS_TYPE = {"llm": "generation", "retrieval": "retriever", "tool": "tool"}

    def __init__(self):
        from langfuse import get_client, propagate_attributes  # lazy import

        self.lf, self._propagate = get_client(), propagate_attributes

    def open_trace(self, name, fields):
        return _LangfuseHandle(self.lf, self._propagate, "span", name, fields, fields.get("user_id"), fields.get("session_id"))

    def open_span(self, name, kind, fields):
        return _LangfuseHandle(self.lf, self._propagate, self.AS_TYPE.get(kind, "span"), name, fields)

    def flush(self, timeout=5.0):
        self.lf.flush()


class _LangSmithHandle:
    def __init__(self, ls, run_type, name, fields):
        self.ls, self.run_type, self.name, self.fields = ls, run_type, name, fields
        self.outputs = None

    def __enter__(self):
        self.cm = self.ls.trace(self.name, self.run_type, inputs={"input": self.fields.get("input")},
                                metadata={k: v for k, v in self.fields.items() if k in ("user_id", "session_id")})
        self.rt = self.cm.__enter__()

    def update(self, fields):
        if "output" in fields:
            self.outputs = {"output": fields["output"]}

    def __exit__(self, *exc):
        if self.outputs is not None:
            self.rt.end(outputs=self.outputs)
        self.cm.__exit__(*exc)


class LangSmithBridge:
    """UNVERIFIED API (LangSmith SDK). From the LangSmith docs: `import langsmith as ls`; `with ls.trace(name, run_type,
    inputs=...) as rt: rt.end(outputs=...)`; run types "chain" / "llm" / "retriever" / "tool"; environment variables
    LANGSMITH_TRACING=true, LANGSMITH_API_KEY, optional LANGSMITH_PROJECT. The metadata= keyword is from memory.
    NOTE: if you use LangChain or LangGraph components, they trace themselves once these variables are set; this bridge is for
    our own (non-LangChain) code paths."""

    RUN_TYPE = {"llm": "llm", "retrieval": "retriever", "tool": "tool"}

    def __init__(self):
        import langsmith as ls  # lazy import

        self.ls = ls

    def open_trace(self, name, fields):
        return _LangSmithHandle(self.ls, "chain", name, fields)

    def open_span(self, name, kind, fields):
        return _LangSmithHandle(self.ls, self.RUN_TYPE.get(kind, "chain"), name, fields)

    def flush(self, timeout=5.0):
        pass
