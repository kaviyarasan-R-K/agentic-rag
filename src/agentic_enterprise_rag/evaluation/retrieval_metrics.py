import math


def _dedupe(ids):
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def recall_at_k(retrieved, relevant, k: int):
    rel = set(relevant)
    if not rel:
        return None
    return len(set(_dedupe(retrieved)[:k]) & rel) / len(rel)


def precision_at_k(retrieved, relevant, k: int):
    rel = set(relevant)
    if not rel:
        return None
    top = _dedupe(retrieved)[:k]
    return (sum(1 for d in top if d in rel) / len(top)) if top else 0.0


def hit_rate(retrieved, relevant, k: int):
    rel = set(relevant)
    if not rel:
        return None
    return 1.0 if set(_dedupe(retrieved)[:k]) & rel else 0.0


def mrr(retrieved, relevant):
    """Mean reciprocal rank (per item: 1/rank of the first relevant document, 0 if none)."""
    rel = set(relevant)
    if not rel:
        return None
    for rank, d in enumerate(_dedupe(retrieved), start=1):
        if d in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k: int):
    """Binary-relevance nDCG: rewards relevant documents that appear EARLIER in the list."""
    rel = set(relevant)
    if not rel:
        return None
    top = _dedupe(retrieved)[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(top) if d in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0
