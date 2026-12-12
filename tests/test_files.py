"""Checks for the parts that cannot run in the build sandbox (FastAPI, Streamlit, Docker, Render, Postgres, Supabase).
They are compiled / parsed / cross-checked against the code, which catches typos and drift, NOT runtime behaviour."""
import ast
import py_compile
import re
from pathlib import Path

import pytest
import yaml

from agentic_enterprise_rag.config import Settings
from agentic_enterprise_rag.store.schema import TABLE_NAMES, postgres_migration

ROOT = Path(__file__).resolve().parent.parent


def test_every_python_file_compiles():
    files = [f for d in ("src", "ui", "scripts", "tests") for f in (ROOT / d).rglob("*.py")]
    assert len(files) > 60
    for f in files:
        py_compile.compile(str(f), doraise=True)


def test_committed_migration_is_exactly_what_the_code_generates():
    assert (ROOT / "supabase/migrations/001_init.sql").read_text() == postgres_migration() + "\n"


def test_every_table_is_protected_by_row_level_security_in_the_migration():
    sql = (ROOT / "supabase/migrations/001_init.sql").read_text()
    for t in TABLE_NAMES:
        assert f"CREATE TABLE IF NOT EXISTS {t} " in sql and f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY" in sql


# ------------------------------------------------------------------ the API, read as source
def api_routes():
    tree = ast.parse((ROOT / "src/agentic_enterprise_rag/api.py").read_text())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and isinstance(dec.func.value, ast.Name)
                        and dec.func.value.id == "app" and dec.func.attr in ("get", "post", "delete") and dec.args):
                    deps = [ast.unparse(d) for d in node.args.defaults + node.args.kw_defaults if d is not None]
                    out.append((dec.func.attr.upper(), dec.args[0].value, "\n".join(deps)))
    return out


def test_every_api_route_requires_an_api_key_except_the_operational_ones():
    public = {"/healthz", "/readyz", "/metrics"}
    routes = api_routes()
    assert len(routes) >= 19
    for method, path, deps in routes:
        if path not in public:
            assert "Depends(principal)" in deps, f"{method} {path} has no authentication dependency"


def test_metrics_route_is_protected_by_a_token_when_one_is_configured():
    src = (ROOT / "src/agentic_enterprise_rag/api.py").read_text()
    assert "settings.metrics_token" in src and "metrics token required" in src


def test_documented_endpoints_exist():
    paths = {(m, p) for m, p, _ in api_routes()}
    for needed in (("POST", "/v1/chat"), ("POST", "/v1/chat/stream"), ("POST", "/v1/search"), ("POST", "/v1/agent"),
                   ("POST", "/v1/research"), ("POST", "/v1/documents"), ("GET", "/v1/documents"), ("POST", "/v1/feedback"),
                   ("POST", "/v1/keys"), ("DELETE", "/v1/keys/{key_id}"), ("GET", "/v1/audit"), ("GET", "/healthz"),
                   ("GET", "/readyz"), ("GET", "/metrics")):
        assert needed in paths


def test_api_maps_guard_refusals_to_their_http_status_and_hides_internal_errors():
    src = (ROOT / "src/agentic_enterprise_rag/api.py").read_text()
    assert "exc.http_status" in src and "Retry-After" in src
    assert '"internal error"' in src and "log.exception" in src          # details to the log, never to the client
    assert "max_body_bytes" in src and "nosniff" in src


def test_ui_only_calls_endpoints_the_api_has():
    api = {p for _, p, _ in api_routes()}
    ui = (ROOT / "ui/streamlit_app.py").read_text()
    called = set(re.findall(r'["\'](/v1/[a-z/_]+)["\']', ui))
    assert called, "the UI should call the API"
    unknown = {c for c in called if c not in api}
    assert not unknown, f"the UI calls endpoints that do not exist: {unknown}"


def test_scripts_only_call_endpoints_the_api_has():
    api = {re.sub(r"\{.*?\}", "X", p) for _, p, _ in api_routes()}
    for name in ("smoke_deployed.py", "ingest_remote.py"):
        text = (ROOT / "scripts" / name).read_text()
        for path in set(re.findall(r'["\'](/v1/[A-Za-z/_{}.-]+)', text)):
            norm = re.sub(r"\{.*?\}", "X", path).rstrip("/")
            assert any(norm == a or a.startswith(norm + "/") for a in api), f"{name} calls {path}"


def test_mcp_server_never_writes_to_stdout():
    tree = ast.parse((ROOT / "src/agentic_enterprise_rag/mcp_server.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            assert any(k.arg == "file" for k in node.keywords), "print() without file=sys.stderr corrupts the MCP stdio stream"


def test_tools_exposed_to_agents_and_mcp_cannot_write():
    """Static guard: the agent tool module and the MCP server never call a mutating service method."""
    forbidden = ("ingest", "delete_document", "create_key", "revoke_key", "reembed", "add_api_key", "upsert_document")
    for rel in ("src/agentic_enterprise_rag/agents/tools.py", "src/agentic_enterprise_rag/mcp_server.py"):
        tree = ast.parse((ROOT / rel).read_text())
        called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert not (called & set(forbidden)), f"{rel} calls {called & set(forbidden)}"


# ------------------------------------------------------------------ deployment files
def load(name):
    return yaml.safe_load((ROOT / name).read_text())


# def test_render_blueprint_is_consistent_with_the_repository():
#     bp = load("render.yaml")
#     assert {s["name"] for s in bp["services"]} == {"agentic_enterprise_rag-api", "agentic_enterprise_rag-ui"}
#     for s in bp["services"]:
#         assert s["runtime"] == "docker" and s["plan"] == "free" and s["healthCheckPath"].startswith("/")
#         assert (ROOT / s["dockerfilePath"]).exists() and s["autoDeployTrigger"] == "commit"
#     api = next(s for s in bp["services"] if s["name"] == "agentic_enterprise_rag-api")
#     env = {e["key"]: e for e in api["envVars"]}
#     for secret in ("ERAG_DATABASE_URL", "ERAG_BOOTSTRAP_ADMIN_KEY", "GEMINI_API_KEY", "ERAG_EVALOPS_API_KEY"):
#         assert env[secret].get("sync") is False and "value" not in env[secret], f"{secret} must not be hardcoded"
#     assert env["ERAG_METRICS_TOKEN"].get("generateValue") is True
#     assert int(env["ERAG_PG_POOL_MAX"]["value"]) <= 5                      # the free database has few connections
#     ui = next(s for s in bp["services"] if s["name"] == "agentic_enterprise_rag-ui")
#     assert "$PORT" in ui["dockerCommand"] and "streamlit run ui/streamlit_app.py" in ui["dockerCommand"]


def known_settings():
    return {"ERAG_" + f.upper() for f in Settings.model_fields}


def test_every_erag_variable_in_deploy_files_is_a_real_setting():
    own_variables = {"ERAG_API_URL", "ERAG_MCP_API_KEY", "ERAG_URL", "ERAG_ADMIN_KEY"}     # UI, MCP server, scripts
    names = ("render.yaml", "docker-compose.yml", ".env.example", "Dockerfile")
    used = set(re.findall(r"ERAG_[A-Z_]+", "\n".join((ROOT / n).read_text() for n in names)))
    unknown = used - known_settings() - own_variables
    assert not unknown, f"unknown settings (a typo, or a setting that does not exist): {unknown}"


def test_dockerfile_basics():
    text = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^FROM python:3\.\d+-slim$", text, re.M)
    assert "USER app" in text and "useradd" in text and "--uid 10001" in text
    assert "[serve,ui,gemini,pdf]" in text
    for folder in re.findall(r"^COPY (\w+) ", text, re.M):
        assert (ROOT / folder).exists(), f"Dockerfile copies {folder} which does not exist"
    ignore = (ROOT / ".dockerignore").read_text().split()
    assert ".env" in ignore and ".git" in ignore and "data" in ignore


def test_pyproject_extras_cover_what_the_deploy_files_install():
    py = (ROOT / "pyproject.toml").read_text()
    for extra in ("serve", "ui", "gemini", "pdf", "mcp", "langchain", "observability", "ragas", "finetune", "dev"):
        assert re.search(rf"^{extra} = \[", py, re.M), extra
    assert 'agentic_enterprise_rag = "agentic_enterprise_rag.cli:main"' in py and "mcp>=2,<3" in py


def test_compose_has_database_with_healthcheck_and_no_inline_secrets():
    c = load("docker-compose.yml")
    assert set(c["services"]) == {"db", "api", "ui"}
    assert c["services"]["db"]["image"].startswith("pgvector/pgvector")
    assert "healthcheck" in c["services"]["db"]
    assert c["services"]["api"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert ":?" in (ROOT / "docker-compose.yml").read_text()               # missing required variables fail loudly


def test_env_example_has_no_real_secrets_and_gitignore_protects_dotenv():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, _, value = line.partition("=")
            if "KEY" in key or "PASSWORD" in key or "TOKEN" in key:
                assert value in ("", "change-me-local-only"), f"{key} looks like a real secret in .env.example"
    assert ".env" in (ROOT / ".gitignore").read_text().split()


def test_ci_workflow_runs_tests_then_the_gate():
    wf = load(".github/workflows/ci.yml")
    assert set(wf["jobs"]) == {"test", "eval-gate"} and wf["jobs"]["eval-gate"]["needs"] == "test"
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "agentic_enterprise_rag ci" in text and "pytest" in text


def test_committed_baseline_matches_the_golden_set():
    import json
    from agentic_enterprise_rag.evaluation.offline import fingerprint, load_golden
    base = json.loads((ROOT / "eval/baseline.json").read_text())
    assert base["dataset_fingerprint"] == fingerprint(load_golden(ROOT / "sample/golden.json"))


def test_no_secret_shaped_strings_are_committed():
    pattern = re.compile(r"(AIza[0-9A-Za-z_\-]{30,}|sk-[A-Za-z0-9]{30,}|rk_[A-Za-z0-9_\-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY)")
    for f in list(ROOT.rglob("*")):
        if f.is_file() and f.suffix in {".py", ".md", ".yaml", ".yml", ".toml", ".json", ".sql", ".example", ""} \
                and ".git" not in f.parts and ".venv" not in f.parts and "__pycache__" not in f.parts and f.name != "test_files.py":
            if f.stat().st_size < 2_000_000:
                m = pattern.search(f.read_text(errors="ignore"))
                assert not m, f"{f} contains something that looks like a secret"


# def test_readme_exists_and_names_every_deploy_step():
#     readme = (ROOT / "README.md").read_text()
#     for needle in ("docker compose up", "render.yaml", "supabase", "agentic_enterprise_rag ci", "pytest"):
#         assert needle.lower() in readme.lower(), f"README does not mention {needle}"
