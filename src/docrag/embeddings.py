"""Pluggable vectorization backends.

These are intentionally independent from the chat LLM, because the configured
LLM API is a *traditional language model* and not a dedicated embedding model.

Three backends are available:

* ``hashing``            - zero-dependency signed feature hashing. Always works,
                           no model download. Lexical-ish dense vectors.
* ``sentence-transformers`` - local semantic embedding model (optional extra).
* ``api``                - a *separate* OpenAI-compatible ``/embeddings`` endpoint.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, runtime_checkable

from .config import EmbeddingSettings


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Common interface for all embedding backends."""

    @property
    def dim(self) -> int:
        """Dimensionality of the produced vectors."""
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into vectors."""
        ...


class BaseEmbeddingBackend:
    """Base class providing ``embed_text`` on top of ``embed_texts``."""

    @property
    def dim(self) -> int:
        raise NotImplementedError

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


# ---------------------------------------------------------------------------
# Hashing backend
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    # a tiny English stopword set; kept small to stay language-agnostic.
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at",
    "is", "are", "was", "were", "be", "been", "for", "with", "as", "by",
    "this", "that", "it", "from", "its",
}


def _tokenize(text: str) -> list[str]:
    toks = [t.lower() for t in _TOKEN_RE.findall(text)]
    return [t for t in toks if t not in _STOPWORDS and len(t) > 1]


class HashingBackend(BaseEmbeddingBackend):
    """Signed feature hashing (the "hashing trick") into a fixed dense vector.

    Produces unigrams + bigrams, hashes each to an index, and uses a second
    hash for the sign (+1/-1) so that dot products stay unbiased. Vectors are
    L2-normalized when ``normalize`` is set.
    """

    def __init__(self, dim: int = 2048, normalize: bool = True) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self._normalize = normalize

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            tokens = _tokenize(text)
            features = list(tokens)
            # add bigrams for slightly richer context
            for i in range(len(tokens) - 1):
                features.append(tokens[i] + "_" + tokens[i + 1])
            for feat in features:
                h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "little") % self._dim
                sign = 1.0 if (h[4] & 1) == 0 else -1.0
                vec[idx] += sign
            if self._normalize:
                norm = math.sqrt(sum(v * v for v in vec))
                if norm > 0:
                    vec = [v / norm for v in vec]
            out.append(vec)
        return out


# ---------------------------------------------------------------------------
# sentence-transformers backend
# ---------------------------------------------------------------------------


class SentenceTransformersBackend(BaseEmbeddingBackend):
    """Local semantic embeddings via HuggingFace sentence-transformers.

    Requires the optional ``[embeddings]`` extra: ``pip install -e ".[embeddings]"``.
    """

    def __init__(self, model_name: str, normalize: bool = True, batch_size: int = 64) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "sentence-transformers is not installed. Install it with "
                "`pip install -e \".[embeddings]\"` or switch embedding.backend "
                "to 'hashing' or 'api'."
            ) from exc

        self._model = SentenceTransformer(model_name)
        self._normalize = normalize
        self._batch_size = batch_size
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        embs = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
        )
        return [e.tolist() for e in embs]


# ---------------------------------------------------------------------------
# OpenAI-compatible API embedding backend
# ---------------------------------------------------------------------------


class OpenAIEmbeddingBackend(BaseEmbeddingBackend):
    """Embeddings from a *separate* OpenAI-compatible ``/embeddings`` endpoint.

    Only use this when you actually have a dedicated embedding model behind a
    compatible endpoint. It is distinct from the chat LLM.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        batch_size: int = 64,
        timeout: float = 60.0,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(
            base_url=base_url or None,
            api_key=api_key or "missing-key",
            timeout=timeout,
        )
        self._model = model
        self._batch_size = batch_size
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed_text("dimension probe"))
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            resp = self._client.embeddings.create(model=self._model, input=batch)
            out.extend([d.embedding for d in resp.data])
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_embedding_backend(settings: EmbeddingSettings) -> EmbeddingBackend:
    """Build an embedding backend from settings."""
    backend = settings.backend

    if backend == "hashing":
        return HashingBackend(dim=settings.dim, normalize=settings.normalize)

    if backend == "sentence-transformers":
        return SentenceTransformersBackend(
            model_name=settings.model,
            normalize=settings.normalize,
            batch_size=settings.batch_size,
        )

    if backend == "api":
        if not settings.base_url or not settings.model:
            raise ValueError(
                "embedding.backend='api' requires embedding.base_url and "
                "embedding.model to be set"
            )
        return OpenAIEmbeddingBackend(
            base_url=settings.base_url,
            api_key=settings.api_key,
            model=settings.model,
            batch_size=settings.batch_size,
        )

    raise ValueError(f"Unknown embedding backend: {backend!r}")
