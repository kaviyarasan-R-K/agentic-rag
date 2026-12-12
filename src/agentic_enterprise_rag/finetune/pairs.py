import json
import random
import re
from pathlib import Path

from ..bm25 import BM25
from ..ingest.chunking import embed_input
from ..llm import content_words
from ..textutil import tokenize

_SENT = re.compile(r"(?<=[.!?])\s+")


def heuristic_questions(chunk: dict, idf) -> list[str]:
    """Three cheap query styles. `idf` maps a lower-cased word to its rarity in the corpus (higher = rarer)."""
    out = []
    heading = (chunk.get("heading") or "").strip()
    if heading:
        out.append(f"How does {heading.lower()} work?")
    words = [w for w in dict.fromkeys(w.lower() for w in content_words(chunk["text"]))]
    words.sort(key=lambda w: -idf(w))
    if len(words) >= 3:
        out.append(" ".join(words[:3]))                                   # keyword style, like real search queries
    sentences = [s for s in _SENT.split(chunk["text"]) if len(s.split()) >= 6]
    if sentences:                                                         # inverse cloze: the sentence minus its rarest word
        s = sentences[0]
        sw = sorted(set(content_words(s)), key=lambda w: -idf(w.lower()))
        if sw:
            out.append(re.sub(rf"\b{re.escape(sw[0])}\b", "", s, count=1).strip(" .") + "?")
    return out


def llm_questions(router, chunk: dict, user_id: str = "finetune") -> list[str]:
    """UNVERIFIED with a live model: ask for 2 realistic user questions per chunk as a JSON list; fall back to []."""
    from ..llm import Prompt

    prompt = Prompt("You write realistic search questions. Reply with a JSON list of 2 short questions a user might ask "
                    "that this passage answers. Do not copy sentences from the passage.", chunk["text"], "expand",
                    {"question": chunk["text"]})
    try:
        data = json.loads(router.generate(prompt, user_id).text)
    except Exception:                                                     # noqa: BLE001
        return []
    return [q for q in data if isinstance(q, str) and 8 <= len(q) <= 200][:2] if isinstance(data, list) else []


def build_pairs(chunks: list[dict], question_fn=None, negatives_per_pair: int = 1) -> list[dict]:
    """chunks: [{'id','source','title','heading','text'}] -> [{'query','positive','negative','chunk_id','source'}]."""
    texts = [embed_input(c["title"], c["heading"], c["text"]) for c in chunks]
    bm25 = BM25([tokenize(t) for t in texts])
    idf = lambda w: bm25.idf_of(tokenize(w)[0]) if tokenize(w) else 0.0                      # noqa: E731
    question_fn = question_fn or (lambda c: heuristic_questions(c, idf))
    pairs = []
    for i, c in enumerate(chunks):
        for q in question_fn(c):
            scores = bm25.scores(tokenize(q))
            ranked = sorted(range(len(chunks)), key=lambda j: -scores[j])
            negatives = [texts[j] for j in ranked if j != i and chunks[j]["source"] != c["source"]][:negatives_per_pair]
            pairs.append({"query": q, "positive": texts[i], "negative": negatives[0] if negatives else None,
                          "chunk_id": c["id"], "source": c["source"]})
    return pairs


def split_by_chunk(pairs: list[dict], val_fraction: float = 0.2, seed: int = 7):
    """(train, val) with every chunk entirely on one side."""
    ids = sorted({p["chunk_id"] for p in pairs})
    random.Random(seed).shuffle(ids)
    n_val = max(1, int(len(ids) * val_fraction)) if len(ids) > 1 else 0
    val_ids = set(ids[:n_val])
    return [p for p in pairs if p["chunk_id"] not in val_ids], [p for p in pairs if p["chunk_id"] in val_ids]


def write_jsonl(path, rows) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def chunks_from_store(store, tenant_id: str) -> list[dict]:
    """All chunks of a tenant (admin view: training data is built from the WHOLE corpus, so build it only from documents
    you are allowed to train on; restricted documents must not leak into a model many people can use)."""
    return [{"id": r["id"], "source": r["source"], "title": r["title"], "heading": r["heading"], "text": r["text"]}
            for r in store.load_chunks(tenant_id, [], with_embeddings=False)]
