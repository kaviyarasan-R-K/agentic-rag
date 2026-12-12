import json
import logging

import pytest

from agentic_enterprise_rag.config import Settings
from agentic_enterprise_rag.integrations.bridges import BridgedTracer
from agentic_enterprise_rag.integrations.langchain_adapter import format_docs_text, hits_to_doc_kwargs
from agentic_enterprise_rag.models import Hit
from agentic_enterprise_rag.observability import MultiSink, Tracer, build_bridges, build_sinks
from agentic_enterprise_rag.observability.logging_setup import JsonFormatter
from agentic_enterprise_rag.observability.sinks import LogSink
from agentic_enterprise_rag.observability.tracer import HttpSink, MemorySink
from agentic_enterprise_rag.prom import Metrics


class Handle:
    def __init__(self, log, name, boom=None):
        self.log, self.name, self.boom = log, name, boom

    def __enter__(self):
        if self.boom == "enter":
            raise RuntimeError("enter failed")
        self.log.append(("enter", self.name))
        return self

    def update(self, fields):
        if self.boom == "update":
            raise RuntimeError("update failed")
        self.log.append(("update", self.name, sorted(fields)))

    def __exit__(self, *exc):
        if self.boom == "exit":
            raise RuntimeError("exit failed")
        self.log.append(("exit", self.name))


class FakeBridge:
    def __init__(self, boom=None, fail_open=False):
        self.log, self.boom, self.fail_open = [], boom, fail_open
        self.flushed = False

    def open_trace(self, name, fields):
        if self.fail_open:
            raise RuntimeError("cannot open")
        return Handle(self.log, "trace:" + name, self.boom)

    def open_span(self, name, kind, fields):
        if self.fail_open:
            raise RuntimeError("cannot open")
        return Handle(self.log, f"{kind}:{name}", self.boom)

    def flush(self, timeout=5.0):
        self.flushed = True


def test_tracer_records_spans_with_parent_links():
    sink = MemorySink()
    t = Tracer(sink, env="test", release="r1")
    with t.trace("chat", input="q") as tr:
        with t.span("retrieve", kind="retrieval", input="q") as sp:
            sp.set(output=[1])
            with t.span("inner"):
                pass
        tr.set(output="a")
    d = sink.traces[0]
    assert d["name"] == "chat" and d["env"] == "test" and len(d["spans"]) == 2
    inner = next(s for s in d["spans"] if s["name"] == "inner")
    outer = next(s for s in d["spans"] if s["name"] == "retrieve")
    assert inner["parent_id"] == outer["id"] and outer["kind"] == "retrieval"


def test_tracer_marks_errors_and_does_not_swallow_them():
    sink = MemorySink()
    t = Tracer(sink)
    with pytest.raises(ValueError):
        with t.trace("x"):
            raise ValueError("boom")
    assert sink.traces[0]["status"] == "error" and "ValueError" in sink.traces[0]["error"]


def test_disabled_tracer_and_missing_sink_are_harmless():
    Tracer(None, enabled=False).span("x").__enter__()
    with Tracer(None).trace("x"):
        pass


def test_span_outside_a_trace_is_a_noop():
    with Tracer(MemorySink()).span("lonely") as sp:
        sp.set(output=1)


def test_bridge_mirrors_every_event_in_order():
    sink, bridge = MemorySink(), FakeBridge()
    t = BridgedTracer(sink, [bridge], env="t")
    with t.trace("chat") as tr:
        with t.span("gen", kind="llm") as sp:
            sp.set(model="m")
        tr.set(output="a")
    kinds = [e[:2] for e in bridge.log]
    assert kinds == [("enter", "trace:chat"), ("enter", "llm:gen"), ("update", "llm:gen"), ("exit", "llm:gen"),
                     ("update", "trace:chat"), ("exit", "trace:chat")]
    assert sink.traces and sink.traces[0]["spans"][0]["name"] == "gen"          # our own sink still gets the trace


@pytest.mark.parametrize("boom", ["enter", "update", "exit"])
def test_a_failing_bridge_never_breaks_the_request(boom):
    sink = MemorySink()
    t = BridgedTracer(sink, [FakeBridge(boom=boom), FakeBridge()], env="t")
    with t.trace("chat") as tr:
        with t.span("gen") as sp:
            sp.set(output="x")
        tr.set(output="a")
    assert sink.traces[0]["output"] == "a" if "output" in sink.traces[0] else True
    assert len(sink.traces) == 1


def test_a_bridge_that_cannot_open_is_skipped():
    sink, good = MemorySink(), FakeBridge()
    t = BridgedTracer(sink, [FakeBridge(fail_open=True), good], env="t")
    with t.trace("chat"):
        with t.span("gen"):
            pass
    assert ("enter", "trace:chat") in good.log and len(sink.traces) == 1


def test_bridges_are_off_by_default_and_service_closes_them(make_app):
    assert build_bridges(Settings()) == [] and build_sinks(Settings()) == []
    app = make_app()
    bridge = FakeBridge()
    app.tracer = BridgedTracer(MemorySink(), [bridge], env="t")
    app.close()
    assert bridge.flushed


def test_http_sink_is_only_built_when_both_url_and_key_are_set():
    assert build_sinks(Settings(evalops_url="http://x")) == []
    sinks = build_sinks(Settings(evalops_url="http://127.0.0.1:9", evalops_api_key="ek_" + "x" * 30))
    assert len(sinks) == 1 and isinstance(sinks[0], HttpSink)
    sinks[0].close(0.1)


def test_multisink_isolates_failures():
    class Bad:
        def emit(self, t):
            raise RuntimeError("down")

        def flush(self, timeout=5.0):
            raise RuntimeError("down")
    good = MemorySink()
    m = MultiSink([Bad(), good])
    m.emit({"id": "t1"})
    m.flush(0.1)
    assert good.traces == [{"id": "t1"}] and m.errors >= 2


def test_log_sink_writes_one_json_line(caplog):
    with caplog.at_level(logging.INFO, logger="agentic_enterprise_rag.trace"):
        LogSink().emit({"id": "t1", "name": "chat", "status": "ok", "start_ts": 1.0, "end_ts": 1.5, "spans": [{"name": "gen"}]})
    row = json.loads(caplog.records[-1].getMessage())
    assert row["trace_id"] == "t1" and row["ms"] == 500.0 and row["spans"] == ["gen"]


def test_json_formatter():
    rec = logging.LogRecord("n", logging.WARNING, "f", 1, "hello %s", ("w",), None)
    out = json.loads(JsonFormatter().format(rec))
    assert out["msg"] == "hello w" and out["level"] == "WARNING"


def test_chat_produces_a_trace_with_retrieval_and_llm_spans(make_app):
    sink = MemorySink()
    a = make_app()
    a.tracer = BridgedTracer(sink, [], env="t", enabled=True)
    a.ctx.tracer = a.tracer
    adm = a.admin_principal()
    a.ingest_directory(adm)
    a.chat(adm, "What is the default value of max_retries?")
    a.tracer.flush(1)
    trace = sink.traces[0]
    kinds = {s["kind"] for s in trace["spans"]}
    assert {"retrieval", "llm"} <= kinds and trace["name"] == "chat"
    retrieval = next(s for s in trace["spans"] if s["kind"] == "retrieval")
    out = json.loads(retrieval["output_json"]) if isinstance(retrieval.get("output_json"), str) else retrieval["output"]
    assert out and {"doc_id", "text"} <= set(out[0])


def test_metrics_render_prometheus_text():
    m = Metrics()
    m.describe("x_total", "things")
    m.inc("x_total", route="chat")
    m.inc("x_total", 2, route="chat")
    m.observe("lat_seconds", 0.2, route="chat")
    text = m.render()
    assert 'x_total{route="chat"} 3' in text and "# HELP x_total things" in text and "lat_seconds_bucket" in text
    assert m.value("x_total", route="chat") == 3


# ------------------------------------------------------------------ langchain pure helpers
def test_langchain_helpers():
    hits = [Hit("c1", "a.md", "T", "H", "text one", score=0.5, rank=1), Hit("c2", "b.md", "T2", "", "text two", rank=2)]
    docs = hits_to_doc_kwargs(hits)
    assert docs[0]["page_content"] == "text one" and docs[0]["metadata"]["source"] == "a.md"
    assert format_docs_text(docs) == "[1] a.md: text one\n\n[2] b.md: text two"
