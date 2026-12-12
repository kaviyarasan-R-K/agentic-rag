
import ast
import math
import operator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..security.guard import sanitize_context

MAX_OBSERVATION_CHARS = 1800


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(_Args):
    query: str = Field(min_length=1, max_length=300)
    k: int = Field(default=3, ge=1, le=5)


class ReadArgs(_Args):
    source: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._/-]+$")

    @field_validator("source")
    @classmethod
    def _no_traversal(cls, v):
        if ".." in v or v.startswith("/"):
            raise ValueError("path traversal is not allowed")
        return v


class CalcArgs(_Args):
    expression: str = Field(min_length=1, max_length=120)


class NoArgs(_Args):
    pass


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def safe_calculate(expression: str) -> float:
    """Arithmetic only. Never eval(): eval("__import__('os').system(...)") is the classic agent exploit.
    Supports + - * / // % ** and parentheses; exponents are capped so 9**9**9 cannot freeze the server."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return ev(node.operand) if isinstance(node.op, ast.UAdd) else -ev(node.operand)
        raise ValueError("only numbers and + - * / // % ** ( ) are allowed")

    value = ev(ast.parse(expression.strip(), mode="eval"))
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("result is not a finite number")
    return value


@dataclass
class ToolResult:
    ok: bool
    text: str
    error: str = ""


@dataclass
class AgentContext:
    """What a tool may touch for ONE agent run: the app, the caller, and the evidence collected so far."""
    app: object
    principal: object
    evidence: list = field(default_factory=list)       # Hit objects, numbered 1.. in the order they were first seen

    def add_evidence(self, hit) -> int:
        for i, h in enumerate(self.evidence, 1):
            if h.chunk_id == hit.chunk_id:
                return i
        self.evidence.append(hit)
        return len(self.evidence)


def _search(ctx: AgentContext, a: SearchArgs) -> str:
    hits = ctx.app.retriever.search(ctx.principal, a.query, k=a.k)
    if not hits:
        return "no passages found"
    lines = []
    for h in hits:
        n = ctx.add_evidence(h)
        text, _ = sanitize_context(h.text)
        lines.append(f"[{n}] {h.doc_id}" + (f" > {h.heading}" if h.heading else "") + f": {text}")
    return "\n".join(lines)


def _read(ctx: AgentContext, a: ReadArgs) -> str:
    doc = ctx.app.read_document(ctx.principal, a.source)
    if not doc:
        return "no such document (or you may not read it)"          # same words for both: no hint that it exists
    text, _ = sanitize_context(doc["text"])
    return f"{doc['title']} (version {doc['version']}):\n{text}"


def _calc(ctx: AgentContext, a: CalcArgs) -> str:
    value = safe_calculate(a.expression)
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(round(value, 10))


def _list(ctx: AgentContext, a: NoArgs) -> str:
    docs = ctx.app.list_documents(ctx.principal)
    return "\n".join(f"{d['source']}: {d['title']}" for d in docs) or "no documents"


@dataclass
class ToolSpec:
    name: str
    description: str
    args: type
    fn: object


TOOLS = {t.name: t for t in (
    ToolSpec("search_docs", "Search the knowledge base. args: {\"query\": str, \"k\": 1-5}", SearchArgs, _search),
    ToolSpec("read_document", "Read one whole document. args: {\"source\": \"file.md\"}", ReadArgs, _read),
    ToolSpec("calculate", "Evaluate arithmetic. args: {\"expression\": \"15/100*240\"}", CalcArgs, _calc),
    ToolSpec("list_sources", "List the documents you can read. args: {}", NoArgs, _list),
)}

_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")


def tool_descriptions() -> str:
    return "\n".join(f"- {t.name}: {t.description}" for t in TOOLS.values())


def call_tool(ctx: AgentContext, name: str, args: dict, timeout: float = 10.0) -> ToolResult:
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(False, "", f"unknown tool '{name}'. Available: {', '.join(TOOLS)}")
    try:
        parsed = spec.args(**(args or {}))
    except (ValidationError, TypeError) as exc:
        return ToolResult(False, "", f"invalid arguments for {name}: {str(exc)[:200]}")
    future = _pool.submit(spec.fn, ctx, parsed)
    try:
        text = future.result(timeout=timeout)
    except FutureTimeout:
        future.cancel()
        return ToolResult(False, "", f"{name} timed out after {timeout}s")
    except Exception as exc:                                       # noqa: BLE001
        return ToolResult(False, "", f"{name} failed: {type(exc).__name__}: {str(exc)[:150]}")
    return ToolResult(True, text[:MAX_OBSERVATION_CHARS])
