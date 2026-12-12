"""Offline evaluation of THIS system: run the golden questions through the real pipeline, score each answer, diagnose
every failure, and compare with a committed baseline (the regression gate, same logic as Project 4).

Metrics are the cheap lexical ones (free, deterministic, run in CI). For a deeper check see ragas_run.py and for a
dashboard over time send traces to Project 4 (EvalOps).
"""
import json
import time
from pathlib import Path

from ..util import jdump, sha256_hex
from .gate import DEFAULT_OPS, DEFAULT_RULES, compare, summarize
from .generation_metrics import (answer_relevance_lexical, citation_stats, context_keyword_recall, context_precision,
                                 faithfulness_lexical, is_refusal, keyword_hit_rate, refusal_correct)
from .retrieval_metrics import hit_rate, mrr, ndcg_at_k, recall_at_k


def load_golden(path) -> list[dict]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("golden set has duplicate ids")
    return items


def fingerprint(items) -> str:
    """Content hash of the dataset. A baseline only makes sense against the SAME questions."""
    return sha256_hex(jdump(items))[:12]


def item_metrics(item: dict, answer: str, contexts: list[dict], k: int) -> dict:
    doc_ids = [c["doc_id"] for c in contexts]
    texts = [c["text"] for c in contexts]
    expected = item.get("expected_docs") or []
    has_cite, valid = citation_stats(answer, len(contexts))
    return {
        "recall_at_k": recall_at_k(doc_ids, expected, k), "hit_rate": hit_rate(doc_ids, expected, k),
        "mrr": mrr(doc_ids, expected), "ndcg_at_k": ndcg_at_k(doc_ids, expected, k),
        "context_precision": context_precision(doc_ids, expected),
        "context_keyword_recall": context_keyword_recall(texts, item.get("keywords") or []),
        "faithfulness": faithfulness_lexical(answer, texts),
        "answer_relevance": answer_relevance_lexical(item["question"], answer),
        "answer_keyword_rate": keyword_hit_rate(answer, item.get("keywords") or []),
        "citation_rate": has_cite, "citation_validity": valid,
        "refusal_accuracy": refusal_correct(answer, item.get("answerable", True)),
    }


def diagnose(item: dict, answer: str, metrics: dict, error: str = "") -> str:
    """Which stage most likely failed? A retrieval miss is the ROOT cause of a wrong refusal, so it is checked first."""
    if error:
        return "target_error"
    refused = is_refusal(answer)
    if not item.get("answerable", True):
        return "ok" if refused else "should_have_refused"
    if (metrics.get("recall_at_k") is not None) and metrics["recall_at_k"] < 1.0:
        return "retrieval_miss"
    if refused:
        return "wrong_refusal"
    if metrics.get("faithfulness") is not None and metrics["faithfulness"] < 0.7:
        return "unfaithful"
    if metrics.get("answer_keyword_rate") is not None and metrics["answer_keyword_rate"] < 1.0:
        return "incomplete_answer"
    return "ok"


def evaluate(app, principal, items: list[dict], k: int | None = None) -> list[dict]:
    """Rows in item order. One failing question never stops the run (it becomes a 'target_error' row)."""
    k = k or app.settings.top_k
    rows = []
    for item in items:
        started = time.perf_counter()
        try:
            ans = app.chat(principal, item["question"], top_k=k, use_cache=False)
            contexts = [{"doc_id": h.doc_id, "text": h.text} for h in ans.hits]
            metrics, error, text, cost = item_metrics(item, ans.text, contexts, k), "", ans.text, ans.cost_usd
        except Exception as exc:                                           # noqa: BLE001
            text, contexts, metrics, error, cost = "", [], {"refusal_accuracy": 0.0}, f"{type(exc).__name__}: {exc}", 0.0
        rows.append({"item_key": item["id"], "question": item["question"], "answer": text, "metrics": metrics,
                     "latency_ms": (time.perf_counter() - started) * 1000, "cost_usd": cost, "error": error,
                     "diagnosis": diagnose(item, text, metrics, error), "doc_ids": [c["doc_id"] for c in contexts]})
    return rows


def run_summary(rows) -> dict:
    out = summarize(rows)
    out["failures"] = {}
    for r in rows:
        if r["diagnosis"] != "ok":
            out["failures"][r["diagnosis"]] = out["failures"].get(r["diagnosis"], 0) + 1
    return out


def write_baseline(path, rows, items) -> None:
    Path(path).write_text(json.dumps({"dataset_fingerprint": fingerprint(items), "n_items": len(items),
                                      "rows": [{k: r[k] for k in ("item_key", "metrics", "latency_ms", "cost_usd", "error")}
                                               for r in rows]}, indent=1, sort_keys=True), encoding="utf-8")


def gate_against_baseline(path, rows, items, rules=None) -> dict:
    base = json.loads(Path(path).read_text(encoding="utf-8"))
    report = compare(rows, base["rows"], rules or DEFAULT_RULES, DEFAULT_OPS, candidate_fp=fingerprint(items),
                     baseline_fp=base["dataset_fingerprint"])
    report["candidate_run"] = {"target": "this change", "dataset_name": "golden", "dataset_version": fingerprint(items)}
    report["baseline_run"] = {"target": "committed baseline", "dataset_name": "golden", "dataset_version": base["dataset_fingerprint"]}
    return report
