"""Tests for the embedding backends (hashing only - no network/models)."""

import math

from docrag.embeddings import HashingBackend


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-12)


def test_dimension_matches():
    emb = HashingBackend(dim=512)
    assert emb.dim == 512
    vecs = emb.embed_texts(["hello world", "foo bar"])
    assert len(vecs) == 2
    assert all(len(v) == 512 for v in vecs)


def test_normalized_vectors_have_unit_norm():
    emb = HashingBackend(dim=256, normalize=True)
    v = emb.embed_text("some random text with several words")
    norm = math.sqrt(sum(x * x for x in v))
    assert abs(norm - 1.0) < 1e-5


def test_identical_text_self_similarity_is_one():
    emb = HashingBackend(dim=256)
    a = emb.embed_text("the quick brown fox")
    b = emb.embed_text("the quick brown fox")
    assert abs(_cosine(a, b) - 1.0) < 1e-6


def test_similar_texts_more_similar_than_unrelated():
    emb = HashingBackend(dim=2048)
    base = emb.embed_text("python programming language tutorial")
    close = emb.embed_text("python programming tutorial guide")
    far = emb.embed_text("weather forecast rain tomorrow")
    s_close = _cosine(base, close)
    s_far = _cosine(base, far)
    assert s_close > s_far


def test_empty_text_returns_zero_vector_or_normalized():
    emb = HashingBackend(dim=64, normalize=False)
    v = emb.embed_text("")
    assert len(v) == 64
    assert all(x == 0.0 for x in v)
