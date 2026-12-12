import numpy as np


def evaluate_embedder(embedder, corpus_texts: list[str], corpus_ids: list[str], pairs: list[dict], k: int = 4) -> dict:
    doc_vecs = embedder.embed(corpus_texts, "document")
    queries = [p["query"] for p in pairs]
    q_vecs = embedder.embed(queries, "query")
    scores = q_vecs @ doc_vecs.T
    hits = rr = 0.0
    for row, p in zip(scores, pairs):
        order = np.argsort(-row)
        ranked = [corpus_ids[i] for i in order]
        pos = ranked.index(p["chunk_id"]) if p["chunk_id"] in ranked else len(ranked)
        hits += pos < k
        rr += 1.0 / (pos + 1) if pos < len(ranked) else 0.0
    n = max(1, len(pairs))
    return {f"recall@{k}": hits / n, "mrr": rr / n, "n_queries": len(pairs), "dim": getattr(embedder, "dim", None)}


def compare_embedders(embedders: dict, corpus_texts, corpus_ids, pairs, k: int = 4) -> dict:
    return {name: evaluate_embedder(e, corpus_texts, corpus_ids, pairs, k) for name, e in embedders.items()}


def table(results: dict) -> str:
    keys = [k for k in next(iter(results.values())) if k not in ("n_queries", "dim")]
    lines = ["| model | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |")
    return "\n".join(lines)