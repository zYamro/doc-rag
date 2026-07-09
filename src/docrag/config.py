"""Configuration loading for DocRAG.

Settings are defined with pydantic models and populated from a YAML file.
``${VAR}`` placeholders in the YAML are expanded against environment
variables (and a ``.env`` file loaded via python-dotenv), so secrets never
need to live inside the config file itself.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class LLMSettings(BaseModel):
    """OpenAI-compatible chat-completion endpoint (a traditional LLM).

    Used for generation only; never used to produce embeddings.
    """

    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.3
    max_tokens: int = 1024
    timeout: float = 60.0
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("base_url", "api_key", "model")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class EmbeddingSettings(BaseModel):
    """Independent vectorization backend.

    backend:
      - "hashing": zero-dependency signed feature hashing (dense vectors).
      - "sentence-transformers": local semantic model (needs the extra).
      - "api": a separate OpenAI-compatible /embeddings endpoint.
    """

    backend: str = "hashing"
    model: str = "all-MiniLM-L6-v2"
    dim: int = 2048
    normalize: bool = True
    batch_size: int = 64
    # Only used when backend == "api".
    base_url: str = ""
    api_key: str = ""

    @field_validator("backend")
    @classmethod
    def _validate_backend(cls, v: str) -> str:
        v = v.strip().lower()
        allowed = {"hashing", "sentence-transformers", "api"}
        if v not in allowed:
            raise ValueError(
                f"embedding.backend must be one of {sorted(allowed)}, got {v!r}"
            )
        return v


class VectorStoreSettings(BaseModel):
    type: str = "chroma"
    path: str = "./data/vectorstore"
    collection: str = "documents"

    @field_validator("type")
    @classmethod
    def _validate_type(cls, v: str) -> str:
        v = v.strip().lower()
        allowed = {"chroma", "numpy"}
        if v not in allowed:
            raise ValueError(
                f"vector_store.type must be one of {sorted(allowed)}, got {v!r}"
            )
        return v


class ChunkingSettings(BaseModel):
    strategy: str = "characters"
    chunk_size: int = 800
    overlap: int = 120
    separators: list[str] = Field(
        default_factory=lambda: ["\n\n", "\n", ". ", "! ", "? ", " ", ""]
    )

    @field_validator("strategy")
    @classmethod
    def _validate_strategy(cls, v: str) -> str:
        v = v.strip().lower()
        allowed = {"characters", "tokens"}
        if v not in allowed:
            raise ValueError(
                f"chunking.strategy must be one of {sorted(allowed)}, got {v!r}"
            )
        return v

    @field_validator("chunk_size", "overlap")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 0:
            raise ValueError("chunk_size/overlap must be >= 0")
        return v

    @field_validator("overlap")
    @classmethod
    def _overlap_lt_size(cls, v: int, info) -> int:
        size = info.data.get("chunk_size", 0)
        if v >= size:
            raise ValueError("overlap must be smaller than chunk_size")
        return v


class RetrievalSettings(BaseModel):
    top_k: int = 5
    min_score: float = 0.0


class Settings(BaseModel):
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)


def _expand_vars(value: Any) -> Any:
    """Recursively expand ``${VAR}`` references against ``os.environ``.

    Unreferenced variables expand to the empty string (so unset optional
    fields like the embedding API key become "").
    """

    if isinstance(value, str):
        return _VAR_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand_vars(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_vars(v) for k, v in value.items()}
    return value


def load_settings(config_path: str | os.PathLike | None = None) -> Settings:
    """Load settings from a YAML file.

    Resolution order for the config path:
      1. ``config_path`` argument
      2. ``DOCRAG_CONFIG`` environment variable
      3. ``config.yaml`` in the current directory
      4. built-in defaults (empty/zero config)

    ``.env`` is loaded first so ``${VAR}`` placeholders resolve correctly.
    """

    load_dotenv()

    path: Path | None = None
    candidates: list[Path] = []
    if config_path:
        candidates.append(Path(config_path))
    elif os.environ.get("DOCRAG_CONFIG"):
        candidates.append(Path(os.environ["DOCRAG_CONFIG"]))
    else:
        candidates.append(Path("config.yaml"))

    for c in candidates:
        if c.is_file():
            path = c
            break

    data: dict[str, Any] = {}
    if path is not None:
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Top-level of {path} must be a mapping")
        data = _expand_vars(raw)

    return Settings.model_validate(data)
