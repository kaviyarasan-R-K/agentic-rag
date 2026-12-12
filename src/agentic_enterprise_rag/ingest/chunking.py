
import re

from ..util import sha256_hex

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def parse_markdown(text: str, fallback_title: str):
    """(title, [(heading, body), ...]). Lines inside ``` fences are never headings."""
    title, sections, heading, buf, in_code = None, [], "", [], False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append((heading, body))
        buf.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            flush()
            heading = match.group(2).strip()
            if len(match.group(1)) == 1 and title is None:
                title = heading
        else:
            buf.append(line)
    flush()
    return title or fallback_title, sections


def split_words(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size or size < 1:
        raise ValueError("overlap must be smaller than the chunk size")
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step, out, start = size - overlap, [], 0
    while True:
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            return out
        start += step


def embed_input(title: str, heading: str, text: str) -> str:
    """What the embedding model actually reads: title, heading and body together."""
    head = " > ".join(p for p in (title, heading) if p)
    return f"{head}. {text}" if head else text


def make_chunks(title: str, sections, size: int, overlap: int):
    """[{ord, heading, text, text_hash}] with exact duplicates inside one document removed.
    text_hash covers title+heading+text: an unchanged chunk keeps its embedding when the document is edited."""
    seen, out = set(), []
    for heading, body in sections:
        for piece in split_words(body, size, overlap):
            digest = sha256_hex(f"{title}\n{heading}\n{piece}")
            if digest not in seen:
                seen.add(digest)
                out.append({"ord": len(out), "heading": heading, "text": piece, "text_hash": digest})
    return out
