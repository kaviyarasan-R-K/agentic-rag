import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

GROUP_RE = re.compile(r"^[a-z0-9-]{1,32}$")          # no '_' or '%': these groups are matched with SQL LIKE
ROLE_RANK = {"viewer": 1, "editor": 2, "admin": 3}


class Blocked(Exception):
    """The request was refused on purpose (not an internal error). Carries the HTTP status to use."""

    def __init__(self, reason: str, http_status: int = 400, retry_after: float | None = None):
        super().__init__(reason)
        self.reason, self.http_status, self.retry_after = reason, http_status, retry_after


def clean_groups(groups) -> list[str]:
    out = []
    for g in groups or []:
        g = str(g).strip().lower()
        if not GROUP_RE.match(g):
            raise ValueError(f"invalid group '{g}': use 1-32 characters of a-z, 0-9 and '-'")
        if g not in out:
            out.append(g)
    return sorted(out)


@dataclass(frozen=True)
class Principal:
    """Who is calling. Derived from an API key, never from anything the client claims."""
    tenant_id: str
    key_id: str
    role: str = "viewer"
    groups: tuple = ()
    label: str = ""

    def can(self, needed: str) -> bool:
        return ROLE_RANK.get(self.role, 0) >= ROLE_RANK[needed]

    @property
    def groups_key(self) -> str:
        return ",".join(sorted(self.groups))

    def can_read(self, is_public: bool, acl_groups) -> bool:
        return bool(is_public) or bool(set(self.groups) & set(acl_groups))


@dataclass
class Hit:
    chunk_id: str
    doc_id: str             # the document's source name, e.g. "auth.md" (what the golden set refers to)
    title: str
    heading: str
    text: str
    score: float = 0.0
    rank: int = 0
    vec_score: float = 0.0
    bm25_score: float = 0.0
    support: float = 0.0
    is_public: bool = True
    acl: list = field(default_factory=list)


@dataclass
class Answer:
    text: str = ""
    hits: list = field(default_factory=list)
    citations: list = field(default_factory=list)       # [{"n","doc_id","title","heading","score"}]
    refused: bool = False
    refusal_reason: str | None = None
    cached: str = ""                                    # "", "exact" or "semantic"
    model: str = ""
    provider: str = ""
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    flags: dict = field(default_factory=dict)
    events: list = field(default_factory=list)          # step-by-step record of what the graph did
    conversation_id: str | None = None
    message_id: str | None = None
    trace_id: str | None = None


# ----------------------------------------------------------------------------- API (pydantic) ----
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatRequest(_Strict):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=64)
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_cache: bool = True


class CitationOut(BaseModel):
    n: int
    doc_id: str
    title: str
    heading: str
    score: float


class ContextOut(BaseModel):
    doc_id: str
    text: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut] = []
    contexts: list[ContextOut] = []          # the contract Project 4 (EvalOps) expects from an evaluation target
    refused: bool = False
    refusal_reason: str | None = None
    cached: str = ""
    model: str = ""
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    conversation_id: str | None = None
    message_id: str | None = None
    trace_id: str | None = None
    flags: dict[str, Any] = {}


class SearchRequest(_Strict):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"


class DocumentIn(_Strict):
    source: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._/-]+$")
    text: str = Field(min_length=1)
    title: str | None = Field(default=None, max_length=200)
    access: list[str] = Field(default_factory=list, max_length=20)     # empty = public inside the tenant

    @field_validator("access")
    @classmethod
    def _groups(cls, v):
        return clean_groups(v)

    @field_validator("source")
    @classmethod
    def _no_traversal(cls, v):
        if ".." in v or v.startswith("/"):
            raise ValueError("source must be a relative name without '..'")
        return v


class IngestRequest(_Strict):
    documents: list[DocumentIn] = Field(min_length=1, max_length=50)
    prune: bool = False                      # delete tenant documents that are not in this request


class FeedbackIn(_Strict):
    message_id: str = Field(min_length=1, max_length=64)
    rating: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=1000)


class KeyCreate(_Strict):
    role: Literal["viewer", "editor", "admin"] = "viewer"
    groups: list[str] = Field(default_factory=list, max_length=20)
    label: str = Field(default="", max_length=100)

    @field_validator("groups")
    @classmethod
    def _groups(cls, v):
        return clean_groups(v)


class AgentRequest(_Strict):
    question: str = Field(min_length=1, max_length=4000)
    max_steps: int | None = Field(default=None, ge=1, le=15)


class ResearchRequest(_Strict):
    question: str = Field(min_length=1, max_length=4000)
