"""Shared fixtures. Everything runs offline: SQLite in memory, the hashing embedder, the extractive fake model."""
import pytest

from agentic_enterprise_rag.config import Settings
from agentic_enterprise_rag.service import RagApp

DOCS = "sample/docs"


def fast_settings(**kw):
    base = dict(sqlite_path=":memory:", rate_burst=10**6, rate_per_sec=10**6, daily_token_budget=0,
                daily_cost_budget_usd=0.0, docs_dir=DOCS)
    base.update(kw)
    return Settings(**base)


@pytest.fixture
def make_app():
    apps = []

    def _make(**kw):
        app = RagApp(fast_settings(**kw))
        apps.append(app)
        return app

    yield _make
    for a in apps:
        a.close()


@pytest.fixture
def app(make_app):
    a = make_app()
    a.ingest_directory(a.admin_principal())
    return a


@pytest.fixture
def admin(app):
    return app.admin_principal()


@pytest.fixture
def viewer(app):
    return app.make_principal("viewer")[0]


@pytest.fixture
def full_app(make_app):
    """Corpus plus the three extra documents (one HR-only, one security-only, one poisoned)."""
    a = make_app()
    adm = a.admin_principal()
    a.ingest_directory(adm)
    a.ingest_directory(adm, "sample/extra")
    return a
