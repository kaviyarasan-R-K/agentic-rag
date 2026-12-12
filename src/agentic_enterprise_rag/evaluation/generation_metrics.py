
import json
import re

from ..textutil import tokenize

_REFUSAL = re.compile(
    r"(could not find|couldn't find|can't find|cannot find|not (?:found )?in the (?:documentation|docs|context)|"
    r"no information|unable to find|i don't know|i do not know|can't help with that|cannot help with that)", re.I)
_CITE = re.compile(r"\[(\d+)\]")
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL.search(answer or ""))


def strip_citations(text: str) -> str:
    return _CITE.sub("", text or "")


def keyword_hit_rate(answer: str, keywords):
    """Fraction of expected keywords that appear in the answer. None when the item lists no keywords."""
    if not keywords:
        return None
    toks = set(tokenize(answer or "", drop_stop=False))
    hits = 0
    for kw in keywords:
        kw_toks = tokenize(str(kw), drop_stop=False)
        if kw_toks and all(t in toks for t in kw_toks):
            hits += 1
    return hits / len(keywords)


def faithfulness_lexical(answer: str, context_texts, threshold: float = 0.7):
    """Share of answer sentences whose content words are (mostly) found in the retrieved text.
    None for refusals and empty answers (nothing to verify)."""
    if not answer or is_refusal(answer):
        return None
    ctx = set()
    for text in context_texts:
        ctx.update(tokenize(text))
    counted = supported = 0
    for sentence in _SENT.split(strip_citations(answer)):
        toks = tokenize(sentence)
        if len(toks) < 3:
            continue
        counted += 1
        if sum(1 for t in toks if t in ctx) / len(toks) >= threshold:
            supported += 1
    return (supported / counted) if counted else None


def answer_relevance_lexical(question: str, answer: str):
    """How much of the question's vocabulary the answer touches. A weak proxy for 'answers what was asked'."""
    if not answer or is_refusal(answer):
        return None
    q = set(tokenize(question))
    if not q:
        return None
    a = set(tokenize(answer))
    return len(q & a) / len(q)


def context_precision(retrieved_doc_ids, expected_docs):
    """Average precision over the ranked list: relevant documents near the top score higher.
    None when no document is expected (unanswerable question)."""
    rel = set(expected_docs)
    if not rel:
        return None
    seen, hits, total, found = set(), 0, 0.0, 0
    for d in retrieved_doc_ids:
        if d in seen:
            continue
        seen.add(d)
        found += 1
        if d in rel:
            hits += 1
            total += hits / found
    return (total / len(rel)) if rel else None


def context_keyword_recall(context_texts, keywords):
    """Do the retrieved passages even CONTAIN the facts the answer needs? Separates 'search failed'
    from 'search found it but the model ignored it'."""
    if not keywords:
        return None
    return keyword_hit_rate(" ".join(context_texts), keywords)


def citation_stats(answer: str, n_contexts: int):
    """(has_citation, citation_validity). validity = share of [n] markers that point to a real passage."""
    if not answer or is_refusal(answer):
        return None, None
    cited = [int(x) for x in _CITE.findall(answer)]
    if not cited:
        return 0.0, None
    valid = sum(1 for c in cited if 1 <= c <= n_contexts)
    return 1.0, valid / len(cited)


def refusal_correct(answer: str, answerable: bool) -> float:
    return 1.0 if is_refusal(answer) == (not answerable) else 0.0


def exact_match(pred: str, ref: str) -> float:
    norm = lambda s: " ".join(tokenize(s or "", drop_stop=False))      # noqa: E731
    return 1.0 if norm(pred) == norm(ref) else 0.0


def token_f1(pred: str, ref: str) -> float:
    p, r = tokenize(pred or "", drop_stop=False), tokenize(ref or "", drop_stop=False)
    if not p or not r:
        return 1.0 if p == r else 0.0
    common = 0
    pool = list(r)
    for t in p:
        if t in pool:
            pool.remove(t)
            common += 1
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def json_valid(text: str, required_keys=()) -> float:
    """For apps that must return JSON: 1.0 if it parses and has the required keys."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return 0.0
    if required_keys and not (isinstance(obj, dict) and all(k in obj for k in required_keys)):
        return 0.0
    return 1.0
