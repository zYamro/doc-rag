"""Text chunking strategies.

The default is a recursive character splitter (a faithful reimplementation of
the classic "RecursiveCharacterTextSplitter" algorithm): it tries the given
separators in order to keep paragraphs / sentences intact, recursively falling
back to finer separators, then greedily merges pieces up to ``chunk_size`` with
``overlap`` between successive chunks. All source text is preserved (every piece
ends up in some chunk) and each chunk is an exact substring of the source, so
character offsets stay accurate.

An optional token-based strategy (needs ``tiktoken``) is also available.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ChunkingSettings


@dataclass
class Chunk:
    text: str
    index: int
    start: int  # character offset within the source document
    end: int
    metadata: dict[str, object]

    @property
    def char_count(self) -> int:
        return len(self.text)


# A piece tracked through splitting/merging: (text, start_offset, end_offset).
_Piece = tuple[str, int, int]


def _choose_separator(text: str, separators: list[str]) -> tuple[str, list[str]]:
    """Return (separator, remaining_separators) for the next split level."""
    for i, sep in enumerate(separators):
        if sep == "":
            return "", separators[i + 1 :]
        if sep in text:
            return sep, separators[i + 1 :]
    # nothing matched; fall back to character splitting
    return "", []


def _join(current: list[_Piece], separator: str) -> _Piece:
    text = separator.join(p[0] for p in current)
    start = current[0][1]
    end = current[-1][2]
    return (text, start, end)


def _merge(splits: list[_Piece], separator: str, chunk_size: int, overlap: int) -> list[_Piece]:
    """Greedily merge pieces up to ``chunk_size`` with ``overlap`` sliding window.

    Every input piece is preserved in some output piece (no content loss).
    """
    if not splits:
        return []
    sep_len = len(separator)
    docs: list[_Piece] = []
    current: list[_Piece] = []
    total = 0

    for d_text, d_start, d_end in splits:
        if not d_text:
            continue
        _len = len(d_text)
        added = _len + (sep_len if current else 0)
        if total + added > chunk_size:
            if current:
                docs.append(_join(current, separator))
            # slide the window: drop leading pieces for overlap / to make room
            while current and (
                total > overlap or (total + added > chunk_size and total > 0)
            ):
                first = current.pop(0)
                total -= len(first[0]) + (sep_len if current else 0)
        current.append((d_text, d_start, d_end))
        total += _len + (sep_len if len(current) > 1 else 0)

    if current:
        docs.append(_join(current, separator))
    return docs


def _split_text(
    text: str,
    base: int,
    separators: list[str],
    chunk_size: int,
    overlap: int,
) -> list[_Piece]:
    """Recursively split ``text`` into merged pieces (text, start, end)."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [(text, base, base + len(text))]

    sep, remaining = _choose_separator(text, separators)

    if sep == "":
        # character-level hard split, then merge with empty joiner
        pieces: list[_Piece] = [
            (text[i : i + chunk_size], base + i, base + i + len(text[i : i + chunk_size]))
            for i in range(0, len(text), chunk_size)
        ]
        return _merge(pieces, "", chunk_size, overlap)

    parts = text.split(sep)
    good: list[_Piece] = []
    pos = 0
    for part in parts:
        part_start = base + pos
        if len(part) < chunk_size:
            if part:
                good.append((part, part_start, part_start + len(part)))
        else:
            if remaining:
                good.extend(_split_text(part, part_start, remaining, chunk_size, overlap))
            else:
                if part:
                    good.append((part, part_start, part_start + len(part)))
        pos += len(part) + len(sep)

    return _merge(good, sep, chunk_size, overlap)


def chunk_text(text: str, settings: ChunkingSettings) -> list[Chunk]:
    """Split ``text`` into :class:`Chunk` objects per ``settings``."""
    if not text or not text.strip():
        return []

    if settings.strategy == "tokens":
        return _chunk_tokens(text, settings)

    pieces = _split_text(
        text,
        0,
        list(settings.separators),
        settings.chunk_size,
        settings.overlap,
    )

    chunks: list[Chunk] = []
    for i, (p_text, start, end) in enumerate(pieces):
        stripped = p_text.strip()
        if not stripped:
            continue
        leading = len(p_text) - len(p_text.lstrip())
        start_adj = start + leading
        chunks.append(
            Chunk(
                text=stripped,
                index=len(chunks),
                start=start_adj,
                end=start_adj + len(stripped),
                metadata={},
            )
        )
    return chunks


def _chunk_tokens(text: str, settings: ChunkingSettings) -> list[Chunk]:
    """Token-based chunking using tiktoken (optional)."""
    try:
        import tiktoken
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "tiktoken is required for strategy='tokens'. "
            "Install with `pip install -e \".[tokens]\"` or use strategy='characters'."
        ) from exc

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunk_size = settings.chunk_size
    overlap = settings.overlap

    chunks: list[Chunk] = []
    i = 0
    step = max(chunk_size - overlap, 1)
    prefix_len = 0
    while i < len(tokens):
        piece = tokens[i : i + chunk_size]
        decoded = enc.decode(piece)
        chunks.append(
            Chunk(
                text=decoded,
                index=len(chunks),
                start=prefix_len,
                end=prefix_len + len(decoded),
                metadata={},
            )
        )
        prefix_len += len(decoded)
        if i + chunk_size >= len(tokens):
            break
        i += step
    return chunks
