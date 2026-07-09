"""Vector store backends.

Two implementations share the same interface:

* :class:`ChromaStore` - ChromaDB persistent local vector database (recommended).
* :class:`NumpyStore`  - built-in NumPy cosine store persisted to disk (fallback).

Both rely on an :class:`~docrag.embeddings.EmbeddingBackend` to produce vectors,
keeping vectorization fully decoupled from the chat LLM.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from .config import VectorStoreSettings
from .embeddings import EmbeddingBackend


@dataclass
class ScoredChunk:
    text: str
    source: str
    score: float
    metadata: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class VectorStore(Protocol):
    def add(
        self,
        texts: list[str],
        metadatas: list[dict[str, object]],
        ids: list[str],
    ) -> int:
        """Add (upsert) embedded chunks. Returns the number added."""
        ...

    def query(self, text: str, top_k: int, min_score: float = 0.0) -> list[ScoredChunk]:
        """Embed ``text`` and return the top_k most similar chunks."""
        ...

    def delete_by_source(self, source: str) -> int:
        """Delete all chunks originating from ``source``. Returns count deleted."""
        ...

    def count(self) -> int: ...
    def list_sources(self) -> list[str]: ...
    def clear(self) -> None: ...


def _make_id(source: str, index: int, text: str) -> str:
    h = hashlib.md5(f"{source}::{index}::{text[:64]}".encode("utf-8")).hexdigest()
    return h[:24]


# ---------------------------------------------------------------------------
# ChromaDB store
# ---------------------------------------------------------------------------


class ChromaStore:
    """ChromaDB-backed vector store."""

    def __init__(
        self, settings: VectorStoreSettings, embedder: EmbeddingBackend
    ) -> None:
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "chromadb is not installed. Install it with "
                "`pip install -e \".[chroma]\"` or set vector_store.type='numpy'."
            ) from exc

        self._embedder = embedder
        self._path = settings.path
        Path(self._path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=self._path, settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.collection,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        texts: list[str],
        metadatas: list[dict[str, object]],
        ids: list[str],
    ) -> int:
        if not texts:
            return 0
        embeddings = self._embedder.embed_texts(texts)
        # chromadb metadata values must be primitives
        clean_meta = [_clean_meta(m) for m in metadatas]
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=clean_meta,
        )
        return len(texts)

    def query(self, text: str, top_k: int, min_score: float = 0.0) -> list[ScoredChunk]:
        if self.count() == 0:
            return []
        q_emb = self._embedder.embed_text(text)
        k = min(top_k, self.count())
        res = self._collection.query(query_embeddings=[q_emb], n_results=k)
        results: list[ScoredChunk] = []
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            # cosine space: distance = 1 - similarity
            score = 1.0 - float(dist)
            if score < min_score:
                continue
            results.append(
                ScoredChunk(
                    text=doc or "",
                    source=str((meta or {}).get("source", "")),
                    score=score,
                    metadata=dict(meta or {}),
                )
            )
        return results

    def delete_by_source(self, source: str) -> int:
        res = self._collection.get(where={"source": source})
        ids = res.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception:
            return 0

    def list_sources(self) -> list[str]:
        res = self._collection.get(include=["metadatas"])
        sources: set[str] = set()
        for m in res.get("metadatas") or []:
            if m and m.get("source"):
                sources.add(str(m["source"]))
        return sorted(sources)

    def clear(self) -> None:
        name = self._collection.name
        self._client.delete_collection(name)
        # recreate empty
        self._collection = self._client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )


# ---------------------------------------------------------------------------
# NumPy fallback store
# ---------------------------------------------------------------------------


class NumpyStore:
    """A minimal cosine vector store persisted to disk via NumPy + JSON.

    Suitable for small-to-medium corpora and environments where ChromaDB is
    unavailable. Vectors and metadata are kept in memory and flushed on every
    mutation.
    """

    def __init__(
        self, settings: VectorStoreSettings, embedder: EmbeddingBackend
    ) -> None:
        import numpy as np

        self._np = np
        self._embedder = embedder
        self._path = Path(settings.path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._vec_file = self._path / "vectors.npy"
        self._meta_file = self._path / "meta.json"

        self._ids: list[str] = []
        self._docs: list[str] = []
        self._metas: list[dict[str, object]] = []
        self._matrix: "np.ndarray" | None = None
        self._load()

    def _load(self) -> None:
        np = self._np
        if self._vec_file.exists() and self._meta_file.exists():
            self._matrix = np.load(self._vec_file)
            with self._meta_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            self._ids = data.get("ids", [])
            self._docs = data.get("docs", [])
            self._metas = data.get("metas", [])
        else:
            self._matrix = None

    def _save(self) -> None:
        np = self._np
        if self._matrix is None or len(self._ids) == 0:
            for f in (self._vec_file, self._meta_file):
                if f.exists():
                    f.unlink()
            return
        np.save(self._vec_file, self._matrix)
        with self._meta_file.open("w", encoding="utf-8") as f:
            json.dump(
                {"ids": self._ids, "docs": self._docs, "metas": self._metas},
                f,
                ensure_ascii=False,
            )

    def add(
        self,
        texts: list[str],
        metadatas: list[dict[str, object]],
        ids: list[str],
    ) -> int:
        np = self._np
        if not texts:
            return 0
        new_emb = self._np.array(self._embedder.embed_texts(texts), dtype="float32")

        # upsert: drop existing ids first
        existing = set(self._ids)
        to_drop = {i for i in ids if i in existing}
        if to_drop:
            keep = [k for k, id_ in enumerate(self._ids) if id_ not in to_drop]
            self._ids = [self._ids[k] for k in keep]
            self._docs = [self._docs[k] for k in keep]
            self._metas = [self._metas[k] for k in keep]
            self._matrix = self._matrix[keep] if self._matrix is not None else None

        if self._matrix is None or self._matrix.shape[0] == 0:
            self._matrix = new_emb
        else:
            self._matrix = self._np.vstack([self._matrix, new_emb])
        self._ids.extend(ids)
        self._docs.extend(texts)
        self._metas.extend(metadatas)
        self._save()
        return len(texts)

    def query(self, text: str, top_k: int, min_score: float = 0.0) -> list[ScoredChunk]:
        np = self._np
        if self._matrix is None or len(self._ids) == 0:
            return []
        q = self._np.array(self._embedder.embed_text(text), dtype="float32")
        # cosine via dot product (vectors assumed normalized when normalize=True)
        q_norm = q / (np.linalg.norm(q) + 1e-12)
        m = self._matrix
        m_norm = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
        sims = m_norm @ q_norm
        k = min(top_k, len(self._ids))
        # top-k indices
        idx = self._np.argsort(sims)[::-1][:k]
        results: list[ScoredChunk] = []
        for i in idx:
            score = float(sims[i])
            if score < min_score:
                continue
            results.append(
                ScoredChunk(
                    text=self._docs[i],
                    source=str(self._metas[i].get("source", "")),
                    score=score,
                    metadata=dict(self._metas[i]),
                )
            )
        return results

    def delete_by_source(self, source: str) -> int:
        keep = [
            k for k, m in enumerate(self._metas) if m.get("source") != source
        ]
        deleted = len(self._metas) - len(keep)
        if deleted == 0:
            return 0
        np = self._np
        self._ids = [self._ids[k] for k in keep]
        self._docs = [self._docs[k] for k in keep]
        self._metas = [self._metas[k] for k in keep]
        self._matrix = self._matrix[keep] if self._matrix is not None else None
        self._save()
        return deleted

    def count(self) -> int:
        return len(self._ids)

    def list_sources(self) -> list[str]:
        sources = {str(m.get("source")) for m in self._metas if m.get("source")}
        return sorted(sources)

    def clear(self) -> None:
        self._ids = []
        self._docs = []
        self._metas = []
        self._matrix = None
        self._save()


def _clean_meta(m: dict[str, object]) -> dict[str, object]:
    """Coerce metadata values to JSON/primitive types accepted by chromadb."""
    clean: dict[str, object] = {}
    for k, v in m.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


def get_vector_store(
    settings: VectorStoreSettings, embedder: EmbeddingBackend
) -> VectorStore:
    """Build a vector store; falls back to NumPy if ChromaDB is requested but
    not installed."""
    if settings.type == "numpy":
        return NumpyStore(settings, embedder)

    if settings.type == "chroma":
        try:
            import chromadb  # noqa: F401
        except ImportError:
            import warnings

            warnings.warn(
                "chromadb is not installed; falling back to the NumPy vector "
                "store. Install chromadb (`pip install -e \".[chroma]\"`) for "
                "better performance.",
                RuntimeWarning,
                stacklevel=2,
            )
            return NumpyStore(settings, embedder)
        return ChromaStore(settings, embedder)

    raise ValueError(f"Unknown vector_store.type: {settings.type!r}")
