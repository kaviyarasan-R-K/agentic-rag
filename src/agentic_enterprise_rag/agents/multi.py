
import contextvars
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..evaluation.generation_metrics import faithfulness_lexical, is_refusal
from ..generate import REFUSAL, cited_numbers
from ..models import Hit

MAX_SUBQUESTIONS = 4
_SPLIT = re.compile(r"\?\s+|;\s+|\s+and\s+(?=(?:how|what|where|when|why|can|does|do|is|are|which)\b)", re.I)
_COMPARE = re.compile(r"\b(?:compare|difference between|differences between)\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+)", re.I)
_CITE = re.compile(r"\[(\d+)\]")


@dataclass
class Finding:
    question: str
    answer: str
    hits: list
    refused: bool
    citations: list = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


@dataclass
class MultiResult:
    answer: str = ""
    findings: list = field(default_factory=list)
    citations: list = field(default_factory=list)
    verdict: str = "approved"            # approved | partial | insufficient
    events: list = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    trace_id: str | None = None


def decompose(question: str) -> list[str]:
    """Supervisor logic (rules). A model-based supervisor would replace only this function."""
    q = question.strip()
    m = _COMPARE.search(q)
    if m:
        parts = [m.group(1).strip(" ?,."), m.group(2).strip(" ?,.")]
    else:
        parts = [p.strip(" ?,.") for p in _SPLIT.split(q) if p and p.strip(" ?,.") and p.lower() not in
                 ("how", "what", "where", "when", "why", "can", "does", "do", "is", "are", "which")]
    parts = [p for p in parts if len(p.split()) >= 2]
    return (parts or [q.strip(" ?")])[:MAX_SUBQUESTIONS]


def merge_findings(findings: list):
    """Analyst: one answer, one global passage list, citations renumbered. Returns (text, global_hits)."""
    global_hits: list[Hit] = []
    lines = []
    for f in findings:
        if f.refused or is_refusal(f.answer):
            continue
        local_to_global = {}
        for n in cited_numbers(f.answer, len(f.hits)):
            hit = f.hits[n - 1]
            for gi, g in enumerate(global_hits, 1):
                if g.chunk_id == hit.chunk_id:
                    local_to_global[n] = gi
                    break
            else:
                global_hits.append(hit)
                local_to_global[n] = len(global_hits)
        text = _CITE.sub(lambda m: f"[{local_to_global[int(m.group(1))]}]" if int(m.group(1)) in local_to_global else "",
                         f.answer)
        lines.append(f"{f.question[:1].upper() + f.question[1:]}: {text}" if len(findings) > 1 else text)
    missing = [f.question for f in findings if f.refused or is_refusal(f.answer)]
    if missing and lines:
        lines.append("Not found in the documents: " + "; ".join(missing) + ".")
    return ("\n".join(lines) if lines else REFUSAL), global_hits


class MultiAgent:
    def __init__(self, app, max_revisions: int = 1):
        self.app, self.max_revisions = app, max_revisions

    def _research(self, principal, sub_question: str, k: int | None):
        from ..graph.simple import merge  # noqa: F401  (documented dependency: the same state shape as /chat)

        state = self.app.engine.run({"question": sub_question, "principal": principal, "history": [], "use_cache": True,
                                     "k": k, "flags": {}, "events": [], "loops": 0})
        usage = state.get("usage") or {}
        return Finding(sub_question, state.get("answer_text", REFUSAL), state.get("hits") or [], bool(state.get("refused")),
                       state.get("citations") or [], usage.get("tokens_in", 0), usage.get("tokens_out", 0),
                       usage.get("cost_usd", 0.0))

    def _research_all(self, principal, questions, k=None):
        def task(q):
            return contextvars.copy_context().run(self._research, principal, q, k)
        with ThreadPoolExecutor(max_workers=min(3, len(questions))) as pool:
            return list(pool.map(task, questions))

    def run(self, principal, question: str) -> MultiResult:
        out = MultiResult()
        subs = decompose(question)
        out.events.append({"agent": "supervisor", "detail": f"split into {len(subs)} sub-question(s): {subs}"})
        findings = self._research_all(principal, subs)
        for f in findings:
            out.events.append({"agent": "researcher", "detail": f"{f.question!r} -> "
                               + ("not found" if f.refused else f"answered from {len(f.hits)} passage(s)")})
        revisions = 0
        while True:
            text, evidence = merge_findings(findings)
            out.events.append({"agent": "analyst", "detail": f"merged {sum(not f.refused for f in findings)} finding(s) "
                                                             f"into one answer with {len(evidence)} passage(s)"})
            answered = sum(not (f.refused or is_refusal(f.answer)) for f in findings)
            faith = faithfulness_lexical(text, [h.text for h in evidence]) if evidence else None
            weak = [i for i, f in enumerate(findings) if f.refused or is_refusal(f.answer)]
            grounded = faith is None or faith >= 0.5
            out.events.append({"agent": "critic", "detail": f"coverage {answered}/{len(findings)}, faithfulness "
                               + ("n/a" if faith is None else f"{faith:.2f}")})
            if (weak or not grounded) and revisions < self.max_revisions:
                revisions += 1
                retry = weak or list(range(len(findings)))
                out.events.append({"agent": "critic", "detail": f"asking the researcher to retry {len(retry)} sub-question(s) "
                                                                  "with a wider search (k=8)"})
                redone = self._research_all(principal, [findings[i].question for i in retry], k=8)
                for i, f in zip(retry, redone):
                    findings[i] = f
                continue
            break
        out.answer = text
        out.verdict = ("insufficient" if answered == 0 else "approved" if answered == len(findings) and grounded else "partial")
        out.findings = findings
        out.citations = [{"n": i, "doc_id": h.doc_id, "title": h.title, "heading": h.heading, "score": round(h.score, 4)}
                         for i, h in enumerate(evidence, 1) if i in cited_numbers(text, len(evidence))]
        out.tokens_in = sum(f.tokens_in for f in findings)
        out.tokens_out = sum(f.tokens_out for f in findings)
        out.cost_usd = sum(f.cost_usd for f in findings)
        return out
