
from dataclasses import dataclass, field

from ..redact import redact_text
from ..util import sha256_hex
from .chunking import embed_input, make_chunks, parse_markdown
from .loaders import SourceDoc


@dataclass
class IngestReport:
    docs_new: int = 0
    docs_updated: int = 0
    docs_unchanged: int = 0
    docs_removed: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    redacted_docs: int = 0
    skipped: list = field(default_factory=list)

    def summary(self) -> str:
        return (f"docs: {self.docs_new} new, {self.docs_updated} updated, {self.docs_unchanged} unchanged, "
                f"{self.docs_removed} removed | chunks: {self.chunks_embedded} embedded, {self.chunks_reused} reused"
                f" | {self.redacted_docs} doc(s) had secrets/PII removed | {len(self.skipped)} skipped")


def ingest_documents(store, tenant_id: str, docs: list[SourceDoc], embedder, settings, prune: bool = False) -> IngestReport:
    report = IngestReport()
    seen = set()
    for doc in docs:
        seen.add(doc.source)
        text = doc.text.strip()
        if len(text) > settings.max_upload_chars:
            report.skipped.append(f"{doc.source}: larger than {settings.max_upload_chars} characters")
            continue
        redacted_now = False
        if settings.redact_ingest:
            cleaned = redact_text(text)
            redacted_now = cleaned != text
            text = cleaned
        fallback = doc.source.rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("-", " ").replace("_", " ").title()
        title, sections = parse_markdown(text, doc.title or fallback)
        title = doc.title or title
        groups = sorted(doc.access)
        content_hash = sha256_hex("\x1f".join([title, ",".join(groups), text]))

        existing = store.get_document(tenant_id, doc.source)
        if existing and existing["content_hash"] == content_hash:
            report.docs_unchanged += 1
            continue
        report.redacted_docs += redacted_now          # counted only when the document is actually (re)written

        chunks = make_chunks(title, sections, settings.chunk_words, settings.chunk_overlap)
        if not chunks:
            report.skipped.append(f"{doc.source}: no text after chunking")
            continue
        reusable = store.chunk_embedding_cache(tenant_id, existing["id"]) if existing else {}
        todo = []
        for c in chunks:
            hit = reusable.get(c["text_hash"])
            if hit and hit[0] == embedder.name:
                c["embedding"], c["model"] = hit[1], hit[0]
                report.chunks_reused += 1
            else:
                todo.append(c)
        if todo:
            vectors = embedder.embed([embed_input(title, c["heading"], c["text"]) for c in todo], "document")
            for c, v in zip(todo, vectors):
                c["embedding"], c["model"] = v, embedder.name
            report.chunks_embedded += len(todo)
        result = store.upsert_document(tenant_id, doc.source, title, text, content_hash, groups, chunks)
        if result["created"]:
            report.docs_new += 1
        else:
            report.docs_updated += 1

    if prune:
        for row in store.list_documents(tenant_id):
            if row["source"] not in seen:
                store.delete_document(tenant_id, row["source"])
                report.docs_removed += 1
    return report


def reembed_all(store, tenant_id: str, embedder, batch: int = 64) -> int:
    """After changing the embedding model: re-embed every chunk that has no vector or a vector from another model."""
    done = 0
    while True:
        rows = store.chunks_needing_embedding(tenant_id, embedder.name, batch)
        if not rows:
            return done
        vecs = embedder.embed([embed_input(r["title"], r["heading"], r["text"]) for r in rows], "document")
        for r, v in zip(rows, vecs):
            store.set_chunk_embedding(tenant_id, r["id"], embedder.name, v)
        done += len(rows)
