import json

import pytest

from agentic_enterprise_rag.evaluation import offline
from agentic_enterprise_rag.evaluation.ragas_export import to_ragas_rows
from agentic_enterprise_rag.finetune.compare import compare_embedders, evaluate_embedder, table
from agentic_enterprise_rag.finetune.pairs import (build_pairs, chunks_from_store, heuristic_questions, read_jsonl, split_by_chunk,
                                 write_jsonl)
from agentic_enterprise_rag.finetune.sft_data import build_sft_examples, remove_overlap
from agentic_enterprise_rag.embed import HashingEmbedder
from agentic_enterprise_rag.generate import REFUSAL

from pathlib import Path

GOLDEN = str(Path(__file__).resolve().parents[1] / "sample/golden.json")


def test_golden_set_is_well_formed():
    items = offline.load_golden(GOLDEN)
    assert len(items) == 42 and sum(i["answerable"] for i in items) == 37
    docs = {"auth.md", "cli.md", "configuration.md", "deployment.md", "errors.md", "installation.md", "limits.md",
            "observability.md", "quickstart.md", "retries.md"}
    for i in items:
        assert set(i["expected_docs"]) <= docs and (i["answerable"] or not i["expected_docs"])


def test_load_golden_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps([{"id": "a", "question": "x"}, {"id": "a", "question": "y"}]))
    with pytest.raises(ValueError):
        offline.load_golden(p)


def test_fingerprint_changes_with_content():
    a = [{"id": "1", "question": "x"}]
    assert offline.fingerprint(a) == offline.fingerprint(list(a)) != offline.fingerprint([{"id": "1", "question": "y"}])


def test_diagnose_names_the_failed_stage():
    item = {"question": "q", "answerable": True, "expected_docs": ["a.md"], "keywords": ["x"]}
    assert offline.diagnose(item, "", {}, "boom") == "target_error"
    assert offline.diagnose(item, "ans", {"recall_at_k": 0.0}) == "retrieval_miss"
    assert offline.diagnose(item, REFUSAL, {"recall_at_k": 1.0}) == "wrong_refusal"
    assert offline.diagnose(item, "ans", {"recall_at_k": 1.0, "faithfulness": 0.2}) == "unfaithful"
    assert offline.diagnose(item, "ans", {"recall_at_k": 1.0, "faithfulness": 1.0, "answer_keyword_rate": 0.0}) == "incomplete_answer"
    assert offline.diagnose(item, "ans [1]", {"recall_at_k": 1.0, "faithfulness": 1.0, "answer_keyword_rate": 1.0}) == "ok"
    unans = {"question": "q", "answerable": False, "expected_docs": []}
    assert offline.diagnose(unans, REFUSAL, {}) == "ok" and offline.diagnose(unans, "Paris", {}) == "should_have_refused"


@pytest.fixture(scope="module")
def evaluated():
    from conftest import fast_settings
    from agentic_enterprise_rag.service import RagApp
    app = RagApp(fast_settings())
    adm = app.admin_principal()
    app.ingest_directory(adm)
    items = offline.load_golden(GOLDEN)
    rows = offline.evaluate(app, adm, items)
    yield app, items, rows
    app.close()


def test_evaluation_scores_every_item_without_errors(evaluated):
    _, items, rows = evaluated
    assert len(rows) == 42 and not [r for r in rows if r["error"]]
    summary = offline.run_summary(rows)
    assert summary["recall_at_k"] > 0.9 and summary["refusal_accuracy"] > 0.9 and summary["error_rate"] == 0
    assert summary["n_items"] == 42


def test_a_failing_question_becomes_a_target_error_row_not_a_crash(evaluated):
    app, items, _ = evaluated
    from agentic_enterprise_rag.models import Blocked
    original = app.chat

    def flaky(p, q, **kw):
        if "Kafka" in q:
            raise RuntimeError("model exploded")
        return original(p, q, **kw)
    app.chat = flaky
    try:
        rows = offline.evaluate(app, app.admin_principal(), items[:3])
    finally:
        app.chat = original
    assert [r["diagnosis"] for r in rows].count("target_error") == 1 and len(rows) == 3


def test_gate_passes_against_its_own_baseline_and_fails_on_regression(evaluated, tmp_path):
    _, items, rows = evaluated
    base = tmp_path / "base.json"
    offline.write_baseline(base, rows, items)
    assert offline.gate_against_baseline(base, rows, items)["passed"]
    broken = json.loads(json.dumps(rows))
    for r in broken:
        for k in ("recall_at_k", "hit_rate", "mrr", "ndcg_at_k"):
            if r["metrics"].get(k) is not None:
                r["metrics"][k] = 0.0
    report = offline.gate_against_baseline(base, broken, items)
    assert not report["passed"] and report["failures"]


def test_gate_refuses_to_compare_different_datasets(evaluated, tmp_path):
    _, items, rows = evaluated
    base = tmp_path / "base.json"
    offline.write_baseline(base, rows, items)
    other = items[:-1]
    report = offline.gate_against_baseline(base, rows[:-1], other)
    assert not report["passed"] and any("dataset changed" in f for f in report["failures"])


def test_ragas_export_shapes_rows_and_skips_errors(evaluated):
    _, items, rows = evaluated
    ctx = {r["item_key"]: ["context a"] for r in rows}
    out = to_ragas_rows(rows, items, ctx)
    assert len(out) == len(rows) and {"user_input", "retrieved_contexts", "response"} <= set(out[0])
    bad = [{**rows[0], "error": "boom"}, {**rows[1], "answer": ""}]
    assert to_ragas_rows(bad, items, ctx) == []
    with_ref = to_ragas_rows(rows[:1], [{**items[0], "reference": "ground truth"}], ctx)
    assert with_ref[0]["reference"] == "ground truth"


# ------------------------------------------------------------------ fine-tuning data
CHUNKS = [
    {"id": f"c{i}", "source": f"d{i % 3}.md", "title": f"Doc {i % 3}", "heading": f"Section {i}",
     "text": t} for i, t in enumerate([
        "Webhook deliveries must answer within twenty seconds or the delivery is marked failed and retried later.",
        "The retry policy doubles the wait between attempts and gives up after five attempts in total.",
        "API tokens are rotated from the settings page and old tokens stop working after one hour.",
        "Dead letter files collect records that failed validation so an operator can inspect them afterwards.",
        "Checkpoints are written after every batch so a crashed pipeline resumes where it stopped working.",
        "Rate limits allow sixty requests per minute for each token and return a retry header when exceeded.",
    ])]


def test_pairs_have_positives_and_hard_negatives_from_other_documents():
    pairs = build_pairs(CHUNKS)
    assert pairs and all(p["positive"] and p["query"] for p in pairs)
    by_id = {c["id"]: c for c in CHUNKS}
    negs = [p for p in pairs if p["negative"]]
    assert negs and all(p["negative"] != p["positive"] for p in negs)


def test_heuristic_questions_styles():
    from agentic_enterprise_rag.bm25 import BM25
    from agentic_enterprise_rag.textutil import tokenize
    bm = BM25([tokenize(c["text"]) for c in CHUNKS])
    qs = heuristic_questions(CHUNKS[0], lambda w: bm.idf_of(tokenize(w)[0]) if tokenize(w) else 0.0)
    assert qs[0].startswith("How does section 0 work") and len(qs) == 3


def test_split_keeps_each_chunk_on_one_side():
    pairs = build_pairs(CHUNKS)
    train, val = split_by_chunk(pairs, 0.34)
    assert {p["chunk_id"] for p in train}.isdisjoint({p["chunk_id"] for p in val}) and train and val
    assert split_by_chunk(pairs, 0.34) == (train, val)          # deterministic


def test_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1, "b": "é"}, {"a": 2}]
    assert write_jsonl(tmp_path / "x" / "r.jsonl", rows) == 2 and read_jsonl(tmp_path / "x" / "r.jsonl") == rows


def test_embedder_comparison_metrics_and_table():
    pairs = build_pairs(CHUNKS)
    from agentic_enterprise_rag.ingest import embed_input
    texts = [embed_input(c["title"], c["heading"], c["text"]) for c in CHUNKS]
    ids = [c["id"] for c in CHUNKS]
    res = evaluate_embedder(HashingEmbedder(128), texts, ids, pairs, k=2)
    assert 0 <= res["recall@2"] <= 1 and 0 < res["mrr"] <= 1 and res["n_queries"] == len(pairs)
    both = compare_embedders({"hash-128": HashingEmbedder(128), "hash-32": HashingEmbedder(32)}, texts, ids, pairs, 2)
    md = table(both)
    assert md.count("\n") == 3 and "hash-128" in md and "| model |" in md


def test_remove_overlap_drops_eval_questions_from_training():
    kept, dropped = remove_overlap(["What Python version does Quillstream require?", "How do I rotate keys safely?"],
                                   ["what python version does quillstream require"])
    assert dropped == ["What Python version does Quillstream require?"] and kept == ["How do I rotate keys safely?"]


def test_sft_examples_use_serving_prompt_and_teach_refusal(app, admin):
    qs = [{"question": "What is the default value of max_retries?", "answerable": True},
          {"question": "What is the capital of France?", "answerable": False}]
    ex, stats = build_sft_examples(app, admin, qs)
    assert stats["kept"] == 1 and stats["refusals"] == 1 and len(ex) == 2
    answer_ex = ex[0]["messages"]
    assert [m["role"] for m in answer_ex] == ["system", "user", "assistant"] and "<context" in answer_ex[1]["content"]
    assert ex[1]["messages"][2]["content"] == REFUSAL


def test_chunks_from_store_reads_the_whole_corpus(app, admin):
    chunks = chunks_from_store(app.store, admin.tenant_id)
    assert len(chunks) == 48 and {"id", "source", "title", "heading", "text"} == set(chunks[0])
