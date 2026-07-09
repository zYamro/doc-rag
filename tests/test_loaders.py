"""Tests for the document loaders."""

from pathlib import Path

import pytest

from docrag.loaders import (
    UnsupportedDocumentError,
    expand_paths,
    load_document,
)


def test_load_txt(tmp_path: Path):
    p = tmp_path / "note.txt"
    p.write_text("Hello DocRAG.", encoding="utf-8")
    doc = load_document(p)
    assert "Hello DocRAG" in doc.text
    assert doc.metadata["type"] == "text"
    assert doc.metadata["filename"] == "note.txt"


def test_load_markdown(tmp_path: Path):
    p = tmp_path / "readme.md"
    p.write_text("# Title\n\nSome **markdown** content.", encoding="utf-8")
    doc = load_document(p)
    assert "Title" in doc.text
    assert doc.metadata["type"] == "markdown"


def test_unsupported_extension(tmp_path: Path):
    p = tmp_path / "file.xyz"
    p.write_text("data", encoding="utf-8")
    with pytest.raises(UnsupportedDocumentError):
        load_document(p)


def test_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "nope.txt")


def test_expand_paths_directory(tmp_path: Path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / "c.log").write_text("c", encoding="utf-8")  # unsupported
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.txt").write_text("d", encoding="utf-8")

    flat = expand_paths([str(tmp_path)])
    assert len(flat) == 2  # a.txt, b.md only (non-recursive)

    rec = expand_paths([str(tmp_path)], recursive=True)
    assert len(rec) == 3  # a.txt, b.md, sub/d.txt
