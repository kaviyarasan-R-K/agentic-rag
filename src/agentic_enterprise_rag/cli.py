
import json
import sys
from pathlib import Path

import click

from .config import ConfigError, Settings


def _settings(**overrides) -> Settings:
    try:
        s = Settings.from_env()
    except ConfigError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)
    return s.model_copy(update=overrides) if overrides else s


def _app(**overrides):
    from .service import RagApp

    try:
        return RagApp(_settings(**overrides))
    except (ConfigError, ValueError) as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)


@click.group()
def main():
    """erag: enterprise RAG platform."""


@main.command("init-db")
def init_db():
    app = _app()
    click.echo(f"database ready ({app.store.dialect}); tenant '{app.settings.tenant_name}'; embedder {app.embedder.name}")


@main.group()
def key():
    """API keys."""


@key.command("create")
@click.option("--role", type=click.Choice(["viewer", "editor", "admin"]), default="viewer")
@click.option("--groups", default="", help="comma list of access groups, e.g. hr,staff")
@click.option("--label", default="")
def key_create(role, groups, label):
    app = _app()
    _, plain = app.create_key(app.admin_principal(), role, [g for g in groups.split(",") if g.strip()], label)
    click.echo(plain)
    click.echo("save it now: it is shown once and only its hash is stored", err=True)


@main.command("ingest")
@click.argument("directory", default="sample/docs")
@click.option("--prune", is_flag=True, help="delete tenant documents that are not in DIRECTORY")
def ingest_cmd(directory, prune):
    app = _app()
    report = app.ingest_directory(app.admin_principal(), directory, prune)
    click.echo(report.summary())
    for s in report.skipped:
        click.echo(f"  skipped {s}")


@main.command("reembed")
def reembed_cmd():
    """After changing the embedding model: re-embed every chunk."""
    app = _app()
    click.echo(f"re-embedded {app.reembed(app.admin_principal())} chunk(s) with {app.embedder.name}")


@main.command("ask")
@click.argument("question")
@click.option("--groups", default="", help="act as a caller with these access groups")
def ask(question, groups):
    app = _app()
    principal = app.admin_principal()
    if groups:
        principal, _ = app.make_principal("viewer", [g for g in groups.split(",") if g.strip()])
    ans = app.chat(principal, question)
    click.echo(ans.text)
    for c in ans.citations:
        click.echo(f"  [{c['n']}] {c['doc_id']} {('> ' + c['heading']) if c['heading'] else ''}")
    click.echo(f"({'refused' if ans.refused else 'answered'}, {ans.latency_ms:.0f} ms, cache: {ans.cached or 'miss'})")


@main.command("agent")
@click.argument("question")
def agent_cmd(question):
    app = _app()
    res = app.agent(app.admin_principal(), question)
    for s in res.steps:
        click.echo(f"step {s.n}: {s.tool}({json.dumps(s.args)}) -> {(s.error or s.observation)[:100]!r}")
    click.echo(res.answer)
    click.echo(f"(stopped: {res.stopped})")


@main.command("research")
@click.argument("question")
def research_cmd(question):
    app = _app()
    res = app.research(app.admin_principal(), question)
    for e in res.events:
        click.echo(f"[{e['agent']}] {e['detail']}")
    click.echo(res.answer)
    click.echo(f"(verdict: {res.verdict})")


@main.command("ci")
@click.option("--golden", default="sample/golden.json")
@click.option("--docs", default="sample/docs")
@click.option("--baseline", default="eval/baseline.json")
@click.option("--write-baseline", is_flag=True)
@click.option("--markdown", default="", help="also write the report to this file (for a PR comment)")
@click.option("--live", is_flag=True, help="use the real models from the environment instead of the offline ones")
def ci_cmd(golden, docs, baseline, write_baseline, markdown, live):
    """The regression gate: evaluate the pipeline, compare with the committed baseline, exit 1 on regression.
    Offline by default (hashing embeddings + extractive model): free, deterministic, no keys needed in CI."""
    from .evaluation import offline
    from .evaluation.report import gate_markdown, summary_table
    from .service import RagApp

    big = dict(rate_burst=10**6, rate_per_sec=10**6.0, daily_token_budget=0, daily_cost_budget_usd=0.0)
    if live:
        app = RagApp(_settings(**big))
    else:
        app = RagApp(Settings(sqlite_path=":memory:", docs_dir=docs, **big))
    admin = app.admin_principal()
    app.ingest_directory(admin, docs)
    items = offline.load_golden(golden)
    rows = offline.evaluate(app, admin, items)
    click.echo(summary_table(offline.run_summary(rows)))
    if write_baseline:
        offline.write_baseline(baseline, rows, items)
        click.echo(f"baseline written to {baseline} ({len(items)} items, dataset {offline.fingerprint(items)})")
        return
    if not Path(baseline).exists():
        click.echo(f"FAILED: baseline file {baseline} not found (create it with --write-baseline)", err=True)
        sys.exit(1)
    report = offline.gate_against_baseline(baseline, rows, items)
    report["diagnosis"] = offline.run_summary(rows)["failures"]
    text = gate_markdown(report)
    click.echo(text)
    if markdown:
        Path(markdown).write_text(text, encoding="utf-8")
    sys.exit(0 if report["passed"] else 1)


@main.command("serve")
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8000, type=int)
def serve(host, port):
    import uvicorn

    uvicorn.run("erag.api:app_factory", factory=True, host=host, port=port)


@main.command("mcp")
def mcp_cmd():
    from .mcp_server import main as run

    run()


@main.command("migration")
def migration():
    """Print the Postgres / Supabase SQL for the configured embedding size."""
    from .store.schema import postgres_migration

    click.echo(postgres_migration(_settings().embedding_dim))


@main.command("maintenance")
def maintenance():
    app = _app()
    click.echo(json.dumps(app.maintenance()))


@main.group()
def finetune():
    """Fine-tuning datasets and measurements."""


@finetune.command("build-data")
@click.option("--out-dir", default="data/finetune")
@click.option("--golden", default="sample/golden.json")
def build_data(out_dir, golden):
    from .evaluation.offline import load_golden
    from .finetune import pairs as P
    from .finetune.sft_data import build_sft_examples, remove_overlap

    # a batch job that asks hundreds of questions must not be throttled by the per-key limits meant for clients
    app = _app(rate_burst=10**6, rate_per_sec=10**6.0, daily_token_budget=0, daily_cost_budget_usd=0.0)
    admin = app.admin_principal()
    chunks = P.chunks_from_store(app.store, admin.tenant_id)
    if not chunks:
        click.echo("no chunks: run `erag ingest` first", err=True)
        sys.exit(1)
    pairs = P.build_pairs(chunks)
    train, val = P.split_by_chunk(pairs)
    click.echo(f"embedding data: {len(chunks)} chunks -> {len(pairs)} pairs -> {P.write_jsonl(f'{out_dir}/train.jsonl', train)} train, "
               f"{P.write_jsonl(f'{out_dir}/val.jsonl', val)} val")
    golden_items = load_golden(golden)
    gq = [i["question"] for i in golden_items]
    candidates = [{"question": p["query"], "answerable": True} for p in train if p["query"].endswith("?")]
    kept_q, dropped = remove_overlap([c["question"] for c in candidates], gq)
    candidates = [c for c in candidates if c["question"] in set(kept_q)]
    candidates += [{"question": q["question"], "answerable": False} for q in
                   ({"question": "What is the capital of France?"}, {"question": "Who won the football world cup in 2018?"})]
    examples, stats = build_sft_examples(app, admin, candidates)
    click.echo(f"sft data: {P.write_jsonl(f'{out_dir}/sft.jsonl', examples)} examples {stats}; "
               f"{len(dropped)} training question(s) dropped for overlapping the golden set")


@main.command("demo")
def demo_cmd():
    from .demo import run_demo

    run_demo()
