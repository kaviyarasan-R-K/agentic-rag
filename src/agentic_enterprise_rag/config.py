import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ConfigError(Exception):
    pass


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # --- storage -------------------------------------------------------------------------------
    database_url: str = ""                  # postgresql://... (Supabase pooler). Empty -> SQLite file
    sqlite_path: str = "data/erag.db"
    pg_pool_max: int = Field(5, ge=1, le=50)
    tenant_name: str = "default"
    bootstrap_admin_key: str = ""           # creates tenant + admin key at start-up (>= 32 chars)
    bootstrap_admin_groups: str = ""        # comma list of access groups the bootstrap admin may read

    # --- embeddings ----------------------------------------------------------------------------
    embedding_provider: Literal["hashing", "gemini", "local"] = "hashing"
    embedding_model: str = "gemini-embedding-001"        # used when provider = gemini
    embedding_dim: int = Field(768, ge=8, le=2000)        # pgvector HNSW supports <= 2000 dims
    local_embedding_path: str = ""                       # folder or hub id of a sentence-transformers model (your fine-tuned one)

    # --- ingestion -----------------------------------------------------------------------------
    chunk_words: int = Field(120, ge=20, le=1000)
    chunk_overlap: int = Field(20, ge=0, le=500)
    redact_ingest: bool = True              # remove secrets / PII from documents BEFORE indexing
    max_upload_chars: int = Field(200_000, ge=1000)
    docs_dir: str = "sample/docs"

    # --- retrieval -----------------------------------------------------------------------------
    top_k: int = Field(4, ge=1, le=20)
    candidate_k: int = Field(20, ge=2, le=200)
    mmr_lambda: float = Field(0.75, ge=0.0, le=1.0)      # 1.0 = pure relevance, lower = more diversity
    min_support: float = Field(0.25, ge=0.0, le=1.0)     # below this the answer is "not in the documents"
    max_retrieval_loops: int = Field(1, ge=0, le=3)      # corrective RAG: how many times to rewrite and retry
    query_expansion: bool = False                        # also search paraphrases of the question (costs one extra model call)

    # --- generation / models -------------------------------------------------------------------
    llm_order: str = "fake"                              # comma list tried in order: fake,local,gemini
    gemini_model: str = "gemini-3.5-flash-lite"          # check the current free model names in AI Studio
    local_llm_url: str = ""                              # OpenAI-compatible server (Ollama, vLLM): your fine-tuned model
    local_llm_model: str = ""
    canary_provider: str = ""
    canary_percent: int = Field(0, ge=0, le=100)
    llm_timeout_s: float = Field(30.0, gt=0)
    llm_retries: int = Field(1, ge=0, le=5)
    prompt_version: str = "v1"

    # --- cache ---------------------------------------------------------------------------------
    cache_ttl_s: float = Field(600.0, ge=0)              # 0 disables caching
    semantic_cache: bool = True
    semantic_threshold: float = Field(0.93, ge=0.5, le=1.0)
    redis_url: str = ""                                  # optional shared cache (Render Key Value)

    # --- security ------------------------------------------------------------------------------
    redact_pii: bool = True
    max_question_chars: int = Field(2000, ge=10)
    rate_burst: int = Field(30, ge=1)
    rate_per_sec: float = Field(2.0, gt=0)
    daily_token_budget: int = Field(200_000, ge=0)       # per API key, rolling 24 h; 0 disables
    daily_cost_budget_usd: float = Field(2.0, ge=0)
    cors_origins: str = ""
    metrics_token: str = ""
    max_body_bytes: int = Field(2_000_000, ge=1000)

    # --- agents --------------------------------------------------------------------------------
    agent_max_steps: int = Field(5, ge=1, le=15)
    agent_tool_timeout_s: float = Field(10.0, gt=0)
    graph_engine: Literal["simple", "langgraph"] = "simple"

    # --- observability -------------------------------------------------------------------------
    log_json: bool = False
    env_name: str = "dev"
    release: str = "1.0.0"
    evalops_url: str = ""                    # Project 4 base URL: traces are sent there
    evalops_api_key: str = ""
    langfuse_enabled: bool = False           # also needs LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in the environment
    langsmith_enabled: bool = False          # also needs LANGSMITH_API_KEY in the environment
    retention_days: int = Field(30, ge=1)

    @model_validator(mode="after")
    def _cross_checks(self):
        if self.chunk_overlap >= self.chunk_words:
            raise ValueError("chunk_overlap must be smaller than chunk_words")
        if self.canary_provider and not self.canary_percent:
            raise ValueError("canary_provider is set but canary_percent is 0")
        if self.embedding_provider == "local" and not self.local_embedding_path:
            raise ValueError("embedding_provider=local needs local_embedding_path")
        return self

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        raw = {}
        for name in cls.model_fields:
            value = env.get("ERAG_" + name.upper())
            if value is not None and value != "":
                raw[name] = value
        try:
            return cls(**raw)
        except ValidationError as exc:
            problems = "; ".join(
                f"ERAG_{'.'.join(str(p) for p in e['loc']).upper() or 'SETTINGS'}: {e['msg']}" for e in exc.errors())
            raise ConfigError(f"invalid configuration: {problems}") from exc

    @property
    def uses_postgres(self) -> bool:
        return self.database_url.startswith(("postgres://", "postgresql://"))

    @property
    def llm_names(self) -> list[str]:
        return [n.strip() for n in self.llm_order.split(",") if n.strip()]

    @property
    def admin_groups(self) -> list[str]:
        return [g.strip() for g in self.bootstrap_admin_groups.split(",") if g.strip()]
