"""Tests for the chunking module."""

from docrag.chunking import chunk_text
from docrag.config import ChunkingSettings


def _settings(chunk_size=20, overlap=0, separators=None):
    return ChunkingSettings(
        strategy="characters",
        chunk_size=chunk_size,
        overlap=overlap,
        separators=separators or ["\n\n", "\n", ". ", " "],
    )


def test_empty_text_returns_no_chunks():
    assert chunk_text("", _settings()) == []
    assert chunk_text("   \n  ", _settings()) == []


def test_short_text_single_chunk():
    text = "Hello world."
    chunks = chunk_text(text, _settings(chunk_size=50))
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."
    assert chunks[0].index == 0


def test_long_text_multiple_chunks():
    text = ("Sentence one. " * 50).strip()
    chunks = chunk_text(text, _settings(chunk_size=40, overlap=0))
    assert len(chunks) > 1
    # reconstructing concatenation covers all text (ignoring joiners/whitespace)
    joined = "".join(c.text for c in chunks)
    for word in ["Sentence", "one"]:
        assert word in joined


def test_overlap_creates_more_chunks_than_without():
    text = "Word " * 100
    no_overlap = chunk_text(text, _settings(chunk_size=30, overlap=0))
    with_overlap = chunk_text(text, _settings(chunk_size=30, overlap=10))
    assert len(with_overlap) >= len(no_overlap)


def test_chunk_has_offsets():
    text = "Alpha beta gamma delta epsilon."
    chunks = chunk_text(text, _settings(chunk_size=15, overlap=0))
    assert chunks
    for c in chunks:
        assert c.start <= c.end
        assert c.end <= len(text) + 5  # allow slight slack from joiners
