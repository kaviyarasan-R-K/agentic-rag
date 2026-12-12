"""The command line, the MCP server (a real stdio round trip) and the UI helper functions."""
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from agentic_enterprise_rag.cli import main
from agentic_enterprise_rag.ui_helpers import answer_badges, badge, citation_label, money, parse_sse

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ CLI
@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ERAG_SQLITE_PATH", str(tmp_path / "cli.db"))
    for k in list(os.environ):
        if k.startswith("ERAG_") and k != "ERAG_SQLITE_PATH":
            monkeypatch.delenv(k)
    return tmp_path


def run(*args):
    return CliRunner().invoke(main, list(args), catch_exceptions=False)


def test_cli_ingest_ask_and_key_flow(env):
    assert run("init-db").exit_code == 0
    out = run("ingest", str(ROOT / "sample/docs"))
    assert out.exit_code == 0 and "10 new" in out.output
    again = run("ingest", str(ROOT / "sample/docs"))
    assert "10 unchanged" in again.output
    ans = run("ask", "What is the default value of max_retries?")
    assert ans.exit_code == 0 and "5" in ans.output
    key = run("key", "create", "--role", "viewer", "--groups", "hr", "--label", "t")
    assert key.exit_code == 0 and "rk_" in key.output


def test_cli_ask_as_a_group_member_sees_restricted_documents(env):
    run("ingest", str(ROOT / "sample/docs"))
    run("ingest", str(ROOT / "sample/extra"))
    q = "What is the salary range for L3 engineers?"
    assert "95,000" not in run("ask", q).output
    assert "95,000" in run("ask", q, "--groups", "hr").output


def test_cli_agent_and_research(env):
    run("ingest", str(ROOT / "sample/docs"))
    assert "5" in run("agent", "What is the default value of max_retries?").output
    assert run("research", "What is the default value of max_retries?").exit_code == 0


def test_cli_migration_prints_pgvector_sql(env, monkeypatch):
    monkeypatch.setenv("ERAG_EMBEDDING_DIM", "384")
    out = run("migration").output
    assert "vector(384)" in out and "CREATE EXTENSION IF NOT EXISTS vector" in out


def test_cli_rejects_bad_configuration(env, monkeypatch):
    monkeypatch.setenv("ERAG_TOP_K", "9999")
    res = CliRunner().invoke(main, ["init-db"])
    assert res.exit_code == 1 and "ERAG_TOP_K" in res.output


def test_cli_maintenance_prints_json(env):
    run("init-db")
    assert set(json.loads(run("maintenance").output)) == {"messages", "usage", "audit_log"}


def test_ci_gate_passes_with_the_committed_baseline_and_fails_without(env, tmp_path):
    ok = CliRunner().invoke(main, ["ci", "--golden", str(ROOT / "sample/golden.json"), "--docs", str(ROOT / "sample/docs"),
                                   "--baseline", str(ROOT / "eval/baseline.json"), "--markdown", str(tmp_path / "r.md")])
    assert ok.exit_code == 0 and "PASSED" in ok.output and (tmp_path / "r.md").read_text().startswith("## Evaluation gate")
    missing = CliRunner().invoke(main, ["ci", "--golden", str(ROOT / "sample/golden.json"), "--docs", str(ROOT / "sample/docs"),
                                        "--baseline", str(tmp_path / "nope.json")])
    assert missing.exit_code == 1


def test_ci_gate_fails_when_the_pipeline_gets_worse(env, tmp_path):
    """Break retrieval on purpose (a one-question corpus) and the gate must exit 1."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "retries.md").write_text("# Retries\n\nOnly this page exists.")
    res = CliRunner().invoke(main, ["ci", "--golden", str(ROOT / "sample/golden.json"), "--docs", str(docs),
                                    "--baseline", str(ROOT / "eval/baseline.json")])
    assert res.exit_code == 1 and "FAILED" in res.output


def test_ci_write_baseline_roundtrip(env, tmp_path):
    base = tmp_path / "b.json"
    args = ["--golden", str(ROOT / "sample/golden.json"), "--docs", str(ROOT / "sample/docs"), "--baseline", str(base)]
    assert CliRunner().invoke(main, ["ci", *args, "--write-baseline"]).exit_code == 0
    assert CliRunner().invoke(main, ["ci", *args]).exit_code == 0


def test_finetune_build_data(env, tmp_path):
    run("ingest", str(ROOT / "sample/docs"))
    out = run("finetune", "build-data", "--out-dir", str(tmp_path / "ft"), "--golden", str(ROOT / "sample/golden.json"))
    assert out.exit_code == 0 and "embedding data:" in out.output and "sft data:" in out.output
    for name in ("train.jsonl", "val.jsonl", "sft.jsonl"):
        assert (tmp_path / "ft" / name).stat().st_size > 0
    sft = [json.loads(line) for line in (tmp_path / "ft" / "sft.jsonl").read_text().splitlines()]
    golden = {g["question"].lower() for g in json.loads((ROOT / "sample/golden.json").read_text())}
    users = " ".join(m["content"].lower() for ex in sft for m in ex["messages"] if m["role"] == "user")
    assert not any(f"<question>\n{q}\n</question>" in users for q in golden if "capital of france" not in q and "world cup" not in q)


def test_demo_runs_all_sections(env):
    import re
    out = run("demo").output
    sections = re.findall(r"^(\d+)\. ", out, flags=re.M)
    assert sections == [str(i) for i in range(1, 14)] and "Traceback" not in out


# ------------------------------------------------------------------ MCP over real stdio
def test_mcp_stdio_roundtrip(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from conftest import fast_settings
    from agentic_enterprise_rag.config import Settings
    from agentic_enterprise_rag.service import RagApp

    db = str(tmp_path / "mcp.db")
    seed = RagApp(Settings(sqlite_path=db, rate_burst=10**6, rate_per_sec=10**6, bootstrap_admin_key="rk_" + "a" * 40))
    seed.ingest_directory(seed.admin_principal(), str(ROOT / "sample/docs"))
    seed.ingest_directory(seed.admin_principal(), str(ROOT / "sample/extra"))
    _, plain = seed.make_principal("viewer", [], "mcp")                      # a key WITHOUT the hr group
    seed.close()

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "agentic_enterprise_rag.mcp_server"],
                                       env={"PYTHONPATH": str(ROOT / "src"), "ERAG_SQLITE_PATH": db,
                                            "ERAG_MCP_API_KEY": plain, "PATH": os.environ.get("PATH", "")})
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                ask = await s.call_tool("ask_knowledge_base", {"question": "What Python version does Quillstream require?"})
                listing = await s.call_tool("list_documents", {})
                denied = await s.call_tool("read_document", {"source": "hr-compensation.md"})
                missing = await s.call_tool("read_document", {"source": "nope.md"})
                search = await s.call_tool("search_knowledge_base", {"query": "salary band level L3"})
                resources = [x.uri for x in (await s.list_resources()).resources]
                prompts = [x.name for x in (await s.list_prompts()).prompts]
                return names, ask, listing, denied, missing, search, resources, prompts

    names, ask, listing, denied, missing, search, resources, prompts = asyncio.run(go())
    assert names == {"search_knowledge_base", "ask_knowledge_base", "read_document", "list_documents"}
    assert not ask.is_error and "3.10" in ask.content[0].text
    assert "hr-compensation.md" not in listing.content[0].text
    assert denied.content[0].text == missing.content[0].text                   # restricted == nonexistent
    assert "95,000" not in search.content[0].text
    assert str(resources[0]) == "kb://documents" and prompts == ["answer_with_citations"]


def test_mcp_refuses_to_start_without_a_valid_key(tmp_path):
    import subprocess
    res = subprocess.run([sys.executable, "-m", "agentic_enterprise_rag.mcp_server"], capture_output=True, text=True, timeout=60,
                         env={"PYTHONPATH": str(ROOT / "src"), "ERAG_SQLITE_PATH": str(tmp_path / "x.db"),
                              "ERAG_MCP_API_KEY": "rk_invalid", "PATH": os.environ.get("PATH", "")})
    assert res.returncode == 1 and "missing or not a valid key" in res.stderr and res.stdout == ""


# ------------------------------------------------------------------ UI helpers
def test_badge_escapes_text():
    assert "&lt;script&gt;" in badge("#000000", "<script>") and "<script>" not in badge("#000000", "<script>")


def test_answer_badges_show_only_what_applies():
    assert answer_badges({}) == ""
    html = answer_badges({"cached": "exact", "refused": True, "flags": {"degraded": True, "pii_redacted": True}})
    for text in ("cached (exact)", "not in the documents", "degraded mode", "personal data removed"):
        assert text in html
    assert "blocked" not in answer_badges({"flags": {"degraded": False}})


def test_parse_sse():
    lines = ["event: meta", 'data: {"a": 1}', "", "event: token", 'data: "hello"', "", "data: plain text", "event: done", "data: {}"]
    assert parse_sse(lines) == [("meta", {"a": 1}), ("token", "hello"), ("message", "plain text"), ("done", {})]


def test_small_formatters():
    assert citation_label({"n": 2, "doc_id": "a.md", "heading": "Setup"}) == "[2] a.md > Setup"
    assert citation_label({"n": 1, "doc_id": "a.md"}) == "[1] a.md"
    assert money(0) == "$0" and money(0.00123) == "$0.0012"
