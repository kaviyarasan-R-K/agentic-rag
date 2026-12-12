
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from ..models import clean_groups

MAX_FILE_BYTES = 2_000_000
TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}


@dataclass
class SourceDoc:
    source: str
    text: str
    title: str | None = None
    access: list = field(default_factory=list)


def parse_front_matter(text: str):
    """Returns (meta_dict, body). Only simple `key: value` lines are understood (this is not a YAML parser)."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    for end in range(1, min(len(lines), 30)):
        if lines[end].strip() == "---":
            meta = {}
            for line in lines[1:end]:
                if ":" in line:
                    key, _, value = line.partition(":")
                    meta[key.strip().lower()] = value.strip()
            return meta, "\n".join(lines[end + 1:]).lstrip("\n")
    return {}, text


class _Stripper(HTMLParser):
    SKIP = {"script", "style", "noscript", "template"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
            if tag in ("h1", "h2", "h3", "h4"):
                self.parts.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Visible text only (scripts and styles dropped); headings become Markdown headings so chunking can use them."""
    p = _Stripper()
    p.feed(html)
    return re.sub(r"\n{3,}", "\n\n", "".join(p.parts)).strip()


def _pdf_to_text(path: Path) -> str:
    """UNVERIFIED API: written from the pypdf docs; not run by the author. Scanned PDFs (images) need OCR instead."""
    from pypdf import PdfReader  # lazy import

    return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)


def load_file(path: Path, root: Path) -> SourceDoc:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raw = _pdf_to_text(path)
    else:
        raw = path.read_bytes().decode("utf-8")           # UnicodeDecodeError for binary files: caller reports it
        if suffix in (".html", ".htm"):
            raw = html_to_text(raw)
    meta, body = parse_front_matter(raw)
    access = clean_groups([g for g in re.split(r"[,\s]+", meta.get("access", "")) if g])
    return SourceDoc(source=path.relative_to(root).as_posix(), text=body, title=meta.get("title") or None, access=access)


def load_directory(directory) -> tuple[list[SourceDoc], list[str]]:
    """(documents, skipped_reasons). Never raises for one bad file: it is skipped and reported."""
    root = Path(directory)
    docs, skipped = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        rel = path.relative_to(root).as_posix()
        if path.stat().st_size > MAX_FILE_BYTES:
            skipped.append(f"{rel}: larger than {MAX_FILE_BYTES} bytes")
            continue
        try:
            doc = load_file(path, root)
        except Exception as exc:                                 # noqa: BLE001
            skipped.append(f"{rel}: {type(exc).__name__}: {exc}")
            continue
        if doc.text.strip():
            docs.append(doc)
        else:
            skipped.append(f"{rel}: empty")
    return docs, skipped
