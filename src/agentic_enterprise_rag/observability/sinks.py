"""Where finished traces go. The Tracer (tracer.py) calls sink.emit(trace_dict) once per request.

  MemorySink / HttpSink   in tracer.py (HttpSink sends to Project 4's /v1/ingest on a background thread)
  MultiSink               fan-out: send each trace to several sinks; one failing sink never affects the others
  LogSink                 one JSON line per trace on the logger (shows up in Render's log stream)
  Langfuse / LangSmith    live bridges in integrations/bridges.py (UNVERIFIED API)
"""
import json
import logging

log = logging.getLogger("agentic_enterprise_rag.trace")


class MultiSink:
    def __init__(self, sinks):
        self.sinks = list(sinks)
        self.errors = 0

    def emit(self, trace):
        for sink in self.sinks:
            try:
                sink.emit(trace)
            except Exception:                          # noqa: BLE001  one broken sink must not hide the trace from the others
                self.errors += 1
                log.exception("a trace sink failed")

    def flush(self, timeout: float = 5.0):
        for sink in self.sinks:
            if hasattr(sink, "flush"):
                try:
                    sink.flush(timeout)
                except Exception:                      # noqa: BLE001
                    self.errors += 1


class LogSink:
    def emit(self, trace):
        spans = trace.get("spans", [])
        log.info(json.dumps({"event": "trace", "trace_id": trace.get("id"), "name": trace.get("name"),
                             "status": trace.get("status"), "ms": round((trace["end_ts"] - trace["start_ts"]) * 1000, 1),
                             "spans": [s.get("name") for s in spans]}, default=str))


def build_sinks(settings):
    """The sinks switched on by the settings."""
    from .tracer import HttpSink

    sinks = []
    if settings.evalops_url and settings.evalops_api_key:
        sinks.append(HttpSink(settings.evalops_url, settings.evalops_api_key))
    return sinks


def build_bridges(settings):
    """Live mirrors into Langfuse / LangSmith (see integrations/bridges.py). Off unless switched on in the settings."""
    bridges = []
    if settings.langfuse_enabled:
        from ..integrations.bridges import LangfuseBridge

        bridges.append(LangfuseBridge())
    if settings.langsmith_enabled:
        from ..integrations.bridges import LangSmithBridge

        bridges.append(LangSmithBridge())
    return bridges
