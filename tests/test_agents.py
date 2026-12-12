import pytest

from agentic_enterprise_rag.agents.multi import Finding, MultiAgent, decompose, merge_findings
from agentic_enterprise_rag.agents.react import Agent, HeuristicPlanner, LLMPlanner, ScriptedPlanner
from agentic_enterprise_rag.agents.tools import AgentContext, TOOLS, call_tool, safe_calculate
from agentic_enterprise_rag.generate import REFUSAL
from agentic_enterprise_rag.llm import Completion
from agentic_enterprise_rag.models import Hit


# ------------------------------------------------------------------ calculator
@pytest.mark.parametrize("expr,value", [("1+2*3", 7), ("(1+2)*3", 9), ("15/100*240", 36.0), ("2**10", 1024),
                                         ("7//2", 3), ("7%4", 3), ("-3+5", 2), ("10/4", 2.5)])
def test_safe_calculate_arithmetic(expr, value):
    assert safe_calculate(expr) == value


@pytest.mark.parametrize("expr", ["__import__('os').system('id')", "open('x')", "1+a", "9**9**9", "2**1000", "1/0",
                                   "[1]", "'a'*5", "True+1", "lambda: 1", "(1).__class__"])
def test_safe_calculate_rejects_everything_else(expr):
    with pytest.raises((ValueError, ZeroDivisionError, SyntaxError)):
        safe_calculate(expr)


# ------------------------------------------------------------------ tools
def test_tools_are_read_only_and_named():
    assert set(TOOLS) == {"search_docs", "read_document", "calculate", "list_sources"}


def test_tool_arguments_are_validated(app, admin):
    ctx = AgentContext(app, admin)
    assert not call_tool(ctx, "search_docs", {"query": ""}).ok
    assert not call_tool(ctx, "search_docs", {"query": "x", "k": 99}).ok
    assert not call_tool(ctx, "search_docs", {"query": "x", "extra": 1}).ok
    assert not call_tool(ctx, "read_document", {"source": "../../etc/passwd"}).ok
    r = call_tool(ctx, "nonexistent", {})
    assert not r.ok and "unknown tool" in r.error


def test_tool_failures_become_observations(app, admin):
    ctx = AgentContext(app, admin)
    r = call_tool(ctx, "calculate", {"expression": "1/0"})
    assert not r.ok and "ZeroDivisionError" in r.error


def test_tool_timeout(app, admin, monkeypatch):
    import time
    from agentic_enterprise_rag.agents import tools
    spec = tools.TOOLS["list_sources"]
    monkeypatch.setitem(tools.TOOLS, "list_sources", tools.ToolSpec("list_sources", "", spec.args, lambda c, a: time.sleep(1)))
    r = call_tool(AgentContext(app, admin), "list_sources", {}, timeout=0.05)
    assert not r.ok and "timed out" in r.error


def test_search_tool_numbers_evidence_and_dedupes(app, admin):
    ctx = AgentContext(app, admin)
    first = call_tool(ctx, "search_docs", {"query": "max_retries default", "k": 2})
    n = len(ctx.evidence)
    call_tool(ctx, "search_docs", {"query": "max_retries default", "k": 2})
    assert first.ok and first.text.startswith("[1]") and len(ctx.evidence) == n


def test_read_tool_does_not_reveal_restricted_documents(full_app):
    nobody = full_app.make_principal("viewer", [])[0]
    hr = full_app.make_principal("viewer", ["hr"])[0]
    denied = call_tool(AgentContext(full_app, nobody), "read_document", {"source": "hr-compensation.md"})
    missing = call_tool(AgentContext(full_app, nobody), "read_document", {"source": "nothing-here.md"})
    assert denied.text == missing.text                             # indistinguishable
    assert "95,000" in call_tool(AgentContext(full_app, hr), "read_document", {"source": "hr-compensation.md"}).text


def test_list_sources_only_lists_readable_documents(full_app):
    nobody = full_app.make_principal("viewer", [])[0]
    text = call_tool(AgentContext(full_app, nobody), "list_sources", {}).text
    assert "retries.md" in text and "hr-compensation.md" not in text and "security-runbook.md" not in text


def test_tool_output_is_sanitised_and_capped(full_app):
    admin = full_app.admin_principal()
    r = call_tool(AgentContext(full_app, admin), "read_document", {"source": "vendor-notes.md"})
    assert "attacker@example.com" not in r.text and "[removed: instruction-like text]" in r.text
    assert len(call_tool(AgentContext(full_app, admin), "read_document", {"source": "deployment.md"}).text) <= 1800


# ------------------------------------------------------------------ agent loop
def test_agent_answers_a_docs_question(app, admin):
    res = app.agent(admin, "What is the default value of max_retries?")
    assert res.stopped == "final" and "5" in res.answer and res.citations
    assert [s.tool for s in res.steps] == ["search_docs"] and res.trace_id


def test_agent_uses_the_calculator_for_arithmetic(app, admin):
    res = app.agent(admin, "What is 15% of 240?")
    assert res.steps[0].tool == "calculate" and "36" in res.answer


def test_agent_stops_at_max_steps_and_still_answers(app, admin):
    actions = [{"thought": "t", "tool": "search_docs", "args": {"query": f"max_retries {i}"}} for i in range(10)]
    res = Agent(app, ScriptedPlanner(actions), max_steps=3).run(admin, "What is the default value of max_retries?")
    assert res.stopped == "max_steps" and len(res.steps) == 3 and res.flags["best_effort"] and res.answer


def test_agent_detects_loops(app, admin):
    same = {"thought": "again", "tool": "search_docs", "args": {"query": "retries"}}
    res = Agent(app, ScriptedPlanner([same]), max_steps=6).run(admin, "retries?")
    assert res.stopped == "loop" and len(res.steps) == 1 and "loop" in res.flags


def test_agent_survives_an_unknown_tool(app, admin):
    plan = ScriptedPlanner([{"thought": "x", "tool": "delete_everything", "args": {}}, {"final": REFUSAL}])
    res = Agent(app, plan, max_steps=3).run(admin, "q")
    assert res.steps[0].error and res.stopped == "final"


def test_ungrounded_final_answer_is_replaced(app, admin):
    plan = ScriptedPlanner([{"tool": "search_docs", "args": {"query": "max_retries default"}},
                            {"final": "The moon orbits Jupiter and cheese is made of milk."}])
    res = Agent(app, plan, max_steps=3).run(admin, "What is the default value of max_retries?")
    assert res.flags.get("fallback_extractive") and "moon" not in res.answer


def test_invalid_citations_are_stripped(app, admin):
    plan = ScriptedPlanner([{"tool": "search_docs", "args": {"query": "max_retries default"}},
                            {"final": "The default is five attempts [1] [9]."}])
    res = Agent(app, plan, max_steps=3).run(admin, "What is the default value of max_retries?")
    assert "[9]" not in res.answer


def test_agent_cannot_read_what_its_caller_cannot(full_app):
    nobody = full_app.make_principal("viewer", [])[0]
    res = full_app.agent(nobody, "What salary does an L3 engineer earn?")
    assert "95,000" not in res.answer and "120,000" not in res.answer


class FakeRouter:
    def __init__(self, replies):
        self.replies = list(replies)

    def generate(self, prompt, user_id=""):
        return Completion(self.replies.pop(0), 10, 5, 0.001, "x", "m")


def test_llm_planner_extracts_json_from_chatty_replies():
    assert LLMPlanner._extract_json('Sure! {"tool": "calculate", "args": {"expression": "1+1"}} done') == \
        {"tool": "calculate", "args": {"expression": "1+1"}}
    assert LLMPlanner._extract_json("no json here") is None
    assert LLMPlanner._extract_json('{bad} {"final": "ok"}') == {"final": "ok"}


def test_llm_planner_ends_after_two_invalid_replies():
    planner = LLMPlanner(FakeRouter(["gibberish", "more gibberish"]))
    assert "tool" in planner.next("q", [], [])
    assert "error" in planner.next("q", [], [])


def test_llm_planner_runs_through_the_agent(app, admin):
    planner = LLMPlanner(FakeRouter(['{"thought":"look","tool":"search_docs","args":{"query":"max_retries default"}}',
                                     '{"final":"The default is 5. [1]"}']))
    res = Agent(app, planner, max_steps=4).run(admin, "What is the default value of max_retries?")
    assert res.stopped == "final" and res.tokens_in == 20 and res.cost_usd == pytest.approx(0.002)


def test_llm_planner_error_when_no_model(app, admin):
    from agentic_enterprise_rag.router import AllProvidersFailed

    class Dead:
        def generate(self, *a, **k):
            raise AllProvidersFailed([("a", "down")])
    res = Agent(app, LLMPlanner(Dead()), max_steps=3).run(admin, "q")
    assert res.stopped == "error" and res.answer == REFUSAL


def test_canary_leak_in_planner_output_is_discarded():
    planner = LLMPlanner(FakeRouter(["x"]))
    planner.router = FakeRouter([f'{{"final": "{planner.canary}"}}'])
    assert planner.next("q", [], []).get("thought") == "(invalid reply, retrying)"


# ------------------------------------------------------------------ multi-agent
@pytest.mark.parametrize("q,expected_n", [
    ("How do retries work and what does the webhook timeout default to?", 2),
    ("Compare the viewer role and the admin role", 2),
    ("What is the default value of max_retries?", 1),
    ("a; b; c; d; e; f; g", 1),
])
def test_decompose(q, expected_n):
    parts = decompose(q)
    assert len(parts) == expected_n and len(parts) <= 4


def test_decompose_compare_keeps_both_sides():
    parts = decompose("Compare viewer role and admin role")
    assert "viewer role" in parts[0] and "admin role" in parts[1]


def _f(question, answer, hits, refused=False):
    return Finding(question, answer, hits, refused)


def _h(i, doc):
    return Hit(f"c{i}", doc, "T", "H", f"text {i}", score=1.0)


def test_merge_renumbers_citations_globally():
    f1 = _f("first thing", "Alpha is true [1]. Beta too [2].", [_h(1, "a.md"), _h(2, "b.md")])
    f2 = _f("second thing", "Gamma holds [1].", [_h(2, "b.md")])        # same chunk as f1's [2]
    text, hits = merge_findings([f1, f2])
    assert [h.chunk_id for h in hits] == ["c1", "c2"]
    assert "Gamma holds [2]" in text and "Alpha is true [1]" in text


def test_merge_reports_what_was_not_found():
    ok = _f("known thing", "It is five [1].", [_h(1, "a.md")])
    miss = _f("unknown thing", REFUSAL, [], refused=True)
    text, _ = merge_findings([ok, miss])
    assert "Not found in the documents: unknown thing" in text
    assert merge_findings([miss])[0] == REFUSAL


def test_merge_drops_citations_that_do_not_exist():
    text, hits = merge_findings([_f("q thing", "Claim [1] and [4].", [_h(1, "a.md")]), _f("r thing", "Other [1].", [_h(2, "b.md")])])
    assert "[4]" not in text and len(hits) == 2


def test_research_end_to_end(app, admin):
    res = app.research(admin, "What is the default value of max_retries and how long must vendor webhooks answer within?")
    roles = [e["agent"] for e in res.events]
    assert roles[0] == "supervisor" and "researcher" in roles and "analyst" in roles and "critic" in roles
    assert len(res.findings) == 2 and res.verdict in ("approved", "partial") and res.trace_id


def test_research_verdict_insufficient_and_critic_retry(app, admin):
    res = app.research(admin, "zzqq xxww vvuu")
    assert res.verdict == "insufficient" and res.answer == REFUSAL
    assert any("retry" in e["detail"] for e in res.events if e["agent"] == "critic")


def test_research_respects_access_groups(full_app):
    nobody = full_app.make_principal("viewer", [])[0]
    res = full_app.research(nobody, "What salary does an L3 engineer earn and what is the default max_retries?")
    assert "95,000" not in res.answer and "120,000" not in res.answer
