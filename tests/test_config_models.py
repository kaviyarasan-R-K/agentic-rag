import pytest
from pydantic import ValidationError

from agentic_enterprise_rag.config import ConfigError, Settings
from agentic_enterprise_rag.models import (Blocked, ChatRequest, DocumentIn, FeedbackIn, KeyCreate, Principal, clean_groups)


def test_defaults_are_valid():
    s = Settings()
    assert s.llm_names == ["fake"] and not s.uses_postgres


def test_from_env_reads_prefixed_variables():
    s = Settings.from_env({"ERAG_TOP_K": "7", "ERAG_LLM_ORDER": "local, fake", "OTHER": "x"})
    assert s.top_k == 7 and s.llm_names == ["local", "fake"]


def test_from_env_ignores_empty_values():
    assert Settings.from_env({"ERAG_TOP_K": ""}).top_k == 4


def test_from_env_reports_every_problem_by_variable_name():
    with pytest.raises(ConfigError) as e:
        Settings.from_env({"ERAG_TOP_K": "999", "ERAG_SEMANTIC_THRESHOLD": "0.1"})
    msg = str(e.value)
    assert "ERAG_TOP_K" in msg and "ERAG_SEMANTIC_THRESHOLD" in msg


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        Settings(nonsense=1)


def test_settings_are_frozen():
    with pytest.raises(ValidationError):
        Settings().top_k = 3


@pytest.mark.parametrize("kw", [
    dict(chunk_words=50, chunk_overlap=50),
    dict(canary_provider="local"),
    dict(embedding_provider="local"),
])
def test_cross_field_validation(kw):
    with pytest.raises(ValidationError):
        Settings(**kw)


def test_postgres_detection_and_admin_groups():
    s = Settings(database_url="postgresql://u:p@h/db", bootstrap_admin_groups="hr, finance")
    assert s.uses_postgres and s.admin_groups == ["hr", "finance"]
    assert Settings(database_url="postgres://x").uses_postgres


def test_clean_groups_normalises_and_dedupes():
    assert clean_groups([" HR ", "finance", "hr"]) == ["finance", "hr"]
    assert clean_groups(None) == []


@pytest.mark.parametrize("bad", ["a_b", "a%", "has space", "", "x" * 33, "a,b"])
def test_clean_groups_rejects_characters_that_matter_to_sql_like(bad):
    with pytest.raises(ValueError):
        clean_groups([bad])


def test_principal_role_ranking_and_read_rule():
    p = Principal("t", "k", "editor", ("hr",))
    assert p.can("viewer") and p.can("editor") and not p.can("admin")
    assert p.can_read(True, []) and p.can_read(False, ["hr"]) and not p.can_read(False, ["finance"])
    assert p.groups_key == "hr"


def test_admin_role_is_not_a_group():
    admin = Principal("t", "k", "admin", ())
    assert not admin.can_read(False, ["hr"])


def test_blocked_carries_status():
    b = Blocked("x", 429, retry_after=1.5)
    assert (b.reason, b.http_status, b.retry_after) == ("x", 429, 1.5)


def test_api_models_forbid_extra_fields_and_bad_values():
    with pytest.raises(ValidationError):
        ChatRequest(question="hi", surprise=1)
    with pytest.raises(ValidationError):
        ChatRequest(question="")
    with pytest.raises(ValidationError):
        ChatRequest(question="hi", top_k=99)
    with pytest.raises(ValidationError):
        FeedbackIn(message_id="m", rating=0)


def test_document_in_validates_source_and_groups():
    d = DocumentIn(source="a/b.md", text="x", access=["HR", "hr"])
    assert d.access == ["hr"]
    with pytest.raises(ValidationError):
        DocumentIn(source="../etc passwd", text="x")
    with pytest.raises(ValidationError):
        DocumentIn(source="a.md", text="x", access=["bad_group"])


def test_key_create_defaults_to_least_privilege():
    k = KeyCreate()
    assert k.role == "viewer" and k.groups == []
    with pytest.raises(ValidationError):
        KeyCreate(role="root")
