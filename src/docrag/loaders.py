"""Multi-format document loaders.

Each loader returns a :class:`Document` with extracted plain text plus source
metadata. Supported formats: .txt, .md, .pdf, .docx, .html/.htm.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    text: str
    source: str  # absolute path or "<text>" / "<stream>"
    metadata: dict[str, object] = field(default_factory=dict)


def _read_text(path: Path) -> str:
    encodings = ("utf-8", "utf-8-sig", "gbk", "latin-1")
    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    # last resort: ignore undecodable bytes
    return path.read_text(encoding="utf-8", errors="ignore")


def load_txt(path: Path) -> Document:
    return Document(
        text=_read_text(path),
        source=str(path.resolve()),
        metadata={"filename": path.name, "ext": path.suffix.lower(), "type": "text"},
    )


def load_markdown(path: Path) -> Document:
    # Keep raw markdown text; the chunker / LLM can handle the syntax.
    return Document(
        text=_read_text(path),
        source=str(path.resolve()),
        metadata={"filename": path.name, "ext": path.suffix.lower(), "type": "markdown"},
    )


def load_pdf(path: Path) -> Document:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pypdf is required to load PDF files") from exc

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    text = "\n\n".join(pages).strip()
    return Document(
        text=text,
        source=str(path.resolve()),
        metadata={
            "filename": path.name,
            "ext": path.suffix.lower(),
            "type": "pdf",
            "pages": len(reader.pages),
        },
    )


def load_docx(path: Path) -> Document:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise ImportError("python-docx is required to load .docx files") from exc

    doc = docx.Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    text = "\n\n".join(paragraphs)
    return Document(
        text=text,
        source=str(path.resolve()),
        metadata={"filename": path.name, "ext": path.suffix.lower(), "type": "docx"},
    )


def load_html(path: Path) -> Document:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover
        raise ImportError("beautifulsoup4 is required to load HTML files") from exc

    html = _read_text(path)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # collapse excessive blank lines
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return Document(
        text=text,
        source=str(path.resolve()),
        metadata={"filename": path.name, "ext": path.suffix.lower(), "type": "html"},
    )


_LOADERS = {
    ".txt": load_txt,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".html": load_html,
    ".htm": load_html,
}


class UnsupportedDocumentError(ValueError):
    """Raised when no loader matches a file extension."""


def load_document(path: str | os.PathLike) -> Document:
    """Load a single file by extension."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Document not found: {p}")
    ext = p.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise UnsupportedDocumentError(
            f"Unsupported file type {ext!r} for {p}. "
            f"Supported: {', '.join(sorted(_LOADERS))}"
        )
    doc = loader(p)
    doc.metadata.setdefault("size_bytes", p.stat().st_size)
    return doc


def load_documents(paths: list[str | os.PathLike]) -> list[Document]:
    """Load multiple files; raises on the first failure."""
    docs: list[Document] = []
    for p in paths:
        docs.append(load_document(p))
    return docs


def expand_paths(
    paths: list[str | os.PathLike], *, recursive: bool = False
) -> list[str]:
    """Expand directories and globs into a flat list of supported file paths."""
    supported = set(_LOADERS.keys())
    result: list[str] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        s = str(p.resolve())
        if s not in seen:
            seen.add(s)
            result.append(s)

    for item in paths:
        p = Path(item)
        if p.is_dir():
            iterator = p.rglob("*") if recursive else p.iterdir()
            for child in iterator:
                if child.is_file() and child.suffix.lower() in supported:
                    _add(child)
        elif p.is_file():
            if p.suffix.lower() in supported:
                _add(p)
        else:
            # treat as glob pattern
            parent = p.parent if str(p.parent) else Path(".")
            for match in parent.glob(p.name):
                if match.is_file() and match.suffix.lower() in supported:
                    _add(match)
    return result
