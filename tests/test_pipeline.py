"""Integration tests for the RAG pipeline.

Uses the zero-dependency Hashing backend + NumPy store and a fake LLM, so no
network access or API key is required.
"""

from pathlib import Path

from docrag.config import Settings
from docrag.embeddings import HashingBackend
from docrag.pipeline import RAGPipeline
from docrag.store import get_vector_store


class FakeLLM:
    """Stand-in for the chat LLM that records prompts and returns canned text."""

    def __init__(self, response: str = "FAKE_ANSWER"):
        self.response = response
        self.last_prompt: str = ""
        self.last_system: str | None = None

    def chat(self, prompt, *, system=None, history=None, **kwargs):
        self.last_prompt = prompt
        self.last_system = system
        return self.response

    def chat_stream(self, prompt, **kwargs):
        self.last_prompt = prompt
        yield self.response


def _make_settings(store_path: str) -> Settings:
    return Settings.model_validate(
        {
            "llm": {
                "base_url": "http://localhost:1/v1",
                "api_key": "fake",
                "model": "fake-model",
            },
            "embedding": {"backend": "hashing", "dim": 512, "normalize": True},
            "vector_store": {"type": "numpy", "path": store_path, "collection": "test"},
            "chunking": {"strategy": "characters", "chunk_size": 200, "overlap": 0},
            "retrieval": {"top_k": 3, "min_score": 0.0},
        }
    )


def _make_pipeline(settings: Settings, fake: FakeLLM) -> RAGPipeline:
    embedder = HashingBackend(dim=settings.embedding.dim, normalize=True)
    store = get_vector_store(settings.vector_store, embedder)
    return RAGPipeline(settings, embedder=embedder, store=store, llm=fake)


def test_ingest_and_query(tmp_path: Path):
    settings = _make_settings(str(tmp_path / "store"))
    fake = FakeLLM("The budget is 1000.")
    rag = _make_pipeline(settings, fake)

    doc = tmp_path / "plan.txt"
    doc.write_text(
        "Project Apollo. The total budget is 1000 coins. "
        "The deadline is the end of the year. "
        "The lead engineer is Alice.",
        encoding="utf-8",
    )

    result = rag.ingest([str(doc)])
    assert result.documents == 1
    assert result.chunks >= 1
    assert rag.count() == result.chunks

    q = rag.query("What is the budget?")
    assert q.answer == "The budget is 1000."
    assert q.sources  # retrieved at least one chunk
    # the context must have been passed to the LLM
    assert "budget" in fake.last_prompt.lower()


def test_list_and_remove_source(tmp_path: Path):
    settings = _make_settings(str(tmp_path / "store"))
    fake = FakeLLM()
    rag = _make_pipeline(settings, fake)

    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("alpha content about apples", encoding="utf-8")
    f2.write_text("beta content about bananas", encoding="utf-8")
    rag.ingest([str(f1), str(f2)])

    sources = rag.list_sources()
    assert len(sources) == 2

    removed = rag.remove_source(str(f1.resolve()))
    assert removed >= 1
    assert str(f1.resolve()) not in rag.list_sources()


def test_reingest_upserts(tmp_path: Path):
    settings = _make_settings(str(tmp_path / "store"))
    rag = _make_pipeline(settings, FakeLLM())
    f = tmp_path / "doc.txt"
    f.write_text("original content with enough words to chunk", encoding="utf-8")
    rag.ingest([str(f)])
    first = rag.count()
    # re-ingest same file -> should not duplicate
    rag.ingest([str(f)])
    assert rag.count() == first


def test_summarize_uses_llm(tmp_path: Path):
    settings = _make_settings(str(tmp_path / "store"))
    fake = FakeLLM("Short summary.")
    rag = _make_pipeline(settings, fake)
    f = tmp_path / "doc.txt"
    f.write_text("This is a long document. " * 20, encoding="utf-8")
    res = rag.summarize(str(f))
    assert res.summary == "Short summary."
    assert "long document" in fake.last_prompt.lower()


def test_clear(tmp_path: Path):
    settings = _make_settings(str(tmp_path / "store"))
    rag = _make_pipeline(settings, FakeLLM())
    f = tmp_path / "doc.txt"
    f.write_text("content to clear", encoding="utf-8")
    rag.ingest([str(f)])
    assert rag.count() > 0
    rag.clear()
    assert rag.count() == 0
