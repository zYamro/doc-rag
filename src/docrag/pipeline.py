"""RAG orchestration: ingest, query, summarize, and custom processing.

The pipeline wires together the loaders, chunker, embedding backend, vector
store, and the chat LLM. Vectorization never touches the LLM; the LLM is used
only for generation (Q&A, summaries, custom prompts).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable

from .chunking import Chunk, chunk_text
from .config import Settings
from .embeddings import EmbeddingBackend, get_embedding_backend
from .llm import LLMClient
from .loaders import Document, expand_paths, load_document
from .store import ScoredChunk, VectorStore, get_vector_store

DEFAULT_RAG_SYSTEM = (
    "You are a meticulous assistant that answers questions strictly from the "
    "provided context. If the answer is not present in the context, say you do "
    "not know instead of guessing. Quote or reference the source labels "
    "[1], [2], ... when they support your answer. Respond in the user's language."
)

DEFAULT_RAG_TEMPLATE = (
    "Use the context below to answer the question.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

DEFAULT_SUMMARY_SYSTEM = (
    "You are a skilled summarizer. Produce a clear, faithful, well-structured "
    "summary of the provided content. Respond in the user's language."
)


@dataclass
class IngestResult:
    documents: int = 0
    chunks: int = 0
    sources: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class QueryResult:
    question: str
    answer: str
    sources: list[ScoredChunk] = field(default_factory=list)


@dataclass
class SummarizeResult:
    summary: str
    source: str
    sources: list[str] = field(default_factory=list)


class RAGPipeline:
    """End-to-end RAG pipeline over a persistent vector store."""

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: EmbeddingBackend | None = None,
        store: VectorStore | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or get_embedding_backend(settings.embedding)
        self.store = store or get_vector_store(settings.vector_store, self.embedder)
        # LLM is lazy: only required for generation, not for ingestion.
        self._llm = llm

    # ------------------------------------------------------------------ LLM
    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(self.settings.llm)
        return self._llm

    # --------------------------------------------------------------- ingest
    def ingest(
        self,
        paths: list[str | os.PathLike] | str,
        *,
        recursive: bool = False,
    ) -> IngestResult:
        """Load, chunk, embed, and store documents.

        Accepts file paths, directories, or glob patterns. Re-ingesting the
        same file upserts (old chunks for that source are removed first).
        """
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]

        result = IngestResult()
        file_paths = expand_paths(paths, recursive=recursive)
        if not file_paths:
            result.errors.append("No supported documents found in the given paths.")
            return result

        for fp in file_paths:
            try:
                doc = load_document(fp)
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"{fp}: {exc}")
                continue

            # upsert: remove previous chunks for this source first
            self.store.delete_by_source(doc.source)

            chunks = chunk_text(doc.text, self.settings.chunking)
            if not chunks:
                result.errors.append(f"{fp}: no text extracted")
                continue

            texts = [c.text for c in chunks]
            metas = [self._chunk_metadata(doc, c) for c in chunks]
            ids = [self._chunk_id(doc.source, c) for c in chunks]
            added = self.store.add(texts, metas, ids)

            result.documents += 1
            result.chunks += added
            if doc.source not in result.sources:
                result.sources.append(doc.source)
        return result

    @staticmethod
    def _chunk_metadata(doc: Document, chunk: Chunk) -> dict[str, object]:
        meta: dict[str, object] = {
            "source": doc.source,
            "filename": doc.metadata.get("filename", ""),
            "type": doc.metadata.get("type", ""),
            "chunk_index": chunk.index,
            "start": chunk.start,
            "end": chunk.end,
        }
        # carry over extra doc metadata (pages, etc.) as strings
        for k, v in doc.metadata.items():
            if k not in meta and isinstance(v, (str, int, float, bool)):
                meta[k] = v
        return meta

    @staticmethod
    def _chunk_id(source: str, chunk: Chunk) -> str:
        import hashlib

        h = hashlib.md5(f"{source}::{chunk.index}::{chunk.start}".encode("utf-8"))
        return h.hexdigest()[:24]

    # ---------------------------------------------------------------- query
    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        system: str | None = None,
        template: str | None = None,
    ) -> QueryResult:
        """RAG Q&A: retrieve relevant chunks, then answer with the LLM."""
        top_k = top_k if top_k is not None else self.settings.retrieval.top_k
        min_score = (
            min_score if min_score is not None else self.settings.retrieval.min_score
        )

        sources = self.store.query(question, top_k=top_k, min_score=min_score)
        context = self._format_context(sources)
        tmpl = template or DEFAULT_RAG_TEMPLATE
        prompt = tmpl.format(context=context, question=question)
        answer = self.llm.chat(prompt, system=system or DEFAULT_RAG_SYSTEM)
        return QueryResult(question=question, answer=answer, sources=sources)

    def query_stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        system: str | None = None,
        template: str | None = None,
    ):
        """Streaming variant of :meth:`query`; yields answer text deltas."""
        top_k = top_k if top_k is not None else self.settings.retrieval.top_k
        min_score = (
            min_score if min_score is not None else self.settings.retrieval.min_score
        )
        sources = self.store.query(question, top_k=top_k, min_score=min_score)
        context = self._format_context(sources)
        tmpl = template or DEFAULT_RAG_TEMPLATE
        prompt = tmpl.format(context=context, question=question)
        yield from self.llm.chat_stream(prompt, system=system or DEFAULT_RAG_SYSTEM)

    # ------------------------------------------------------------- summarize
    def summarize(
        self,
        target: str | os.PathLike,
        *,
        max_length: int = 512,
        instruction: str | None = None,
    ) -> SummarizeResult:
        """Summarize a single document file directly with the LLM.

        Reads the file fresh (does not require prior ingestion) and feeds its
        text to the LLM. For very large documents, ingesting first and
        summarizing retrieved chunks is preferable.
        """
        doc = load_document(target)
        text = doc.text.strip()
        if not text:
            raise ValueError(f"No text could be extracted from {target}")

        # truncate to a reasonable input budget to avoid blowing the context
        budget = self.settings.llm.max_tokens * 6  # rough chars-per-token factor
        if len(text) > budget:
            text = text[:budget]

        instr = instruction or (
            f"Summarize the following document in at most ~{max_length} words. "
            "Capture the key points, conclusions, and any actionable items."
        )
        prompt = f"{instr}\n\nDocument:\n{text}\n\nSummary:"
        summary = self.llm.chat(prompt, system=DEFAULT_SUMMARY_SYSTEM)
        return SummarizeResult(summary=summary, source=doc.source)

    def summarize_topic(
        self,
        topic: str,
        *,
        top_k: int | None = None,
    ) -> SummarizeResult:
        """Summarize what the knowledge base contains about a topic (RAG-style)."""
        top_k = top_k or (self.settings.retrieval.top_k * 2)
        sources = self.store.query(topic, top_k=top_k, min_score=0.0)
        if not sources:
            raise ValueError("No relevant content found in the knowledge base.")
        context = self._format_context(sources)
        prompt = (
            "Summarize the key information about the topic based on the "
            "context below.\n\n"
            f"Topic: {topic}\n\nContext:\n{context}\n\nSummary:"
        )
        summary = self.llm.chat(prompt, system=DEFAULT_SUMMARY_SYSTEM)
        return SummarizeResult(
            summary=summary,
            source="<knowledge-base>",
            sources=sorted({s.source for s in sources}),
        )

    # -------------------------------------------------------------- process
    def process(
        self,
        instruction: str,
        *,
        question: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        system: str | None = None,
    ) -> QueryResult:
        """Free-form processing of retrieved context with a custom instruction.

        ``instruction`` describes what to do (e.g. "List all deadlines mentioned").
        ``question`` optionally scopes the retrieval; if omitted, ``instruction``
        is used for retrieval.
        """
        retrieve_with = question or instruction
        top_k = top_k if top_k is not None else self.settings.retrieval.top_k
        min_score = (
            min_score if min_score is not None else self.settings.retrieval.min_score
        )
        sources = self.store.query(retrieve_with, top_k=top_k, min_score=min_score)
        context = self._format_context(sources)
        prompt = (
            f"Instruction: {instruction}\n\n"
            f"Context:\n{context}\n\n"
            "Result:"
        )
        answer = self.llm.chat(
            prompt,
            system=system or "You are a precise document analyst. "
            "Work only from the provided context. Respond in the user's language.",
        )
        return QueryResult(question=instruction, answer=answer, sources=sources)

    # ----------------------------------------------------------------- utils
    @staticmethod
    def _format_context(sources: Iterable[ScoredChunk]) -> str:
        blocks: list[str] = []
        for i, s in enumerate(sources, start=1):
            src_label = s.metadata.get("filename") or s.source or "unknown"
            blocks.append(f"[{i}] (source: {src_label})\n{s.text}")
        return "\n\n".join(blocks) if blocks else "(no relevant context found)"

    # -------------------------------------------------------------- management
    def list_sources(self) -> list[str]:
        return self.store.list_sources()

    def count(self) -> int:
        return self.store.count()

    def remove_source(self, source: str) -> int:
        return self.store.delete_by_source(source)

    def clear(self) -> None:
        self.store.clear()
