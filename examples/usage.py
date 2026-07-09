"""DocRAG usage example.

Run after configuring config.yaml:

    python examples/usage.py

This ingests the sample documents, asks a question, and summarizes one file.
"""

from __future__ import annotations

import sys
from pathlib import Path

from docrag.config import load_settings
from docrag.pipeline import RAGPipeline


def main() -> int:
    # Resolve config.yaml next to the repo root.
    here = Path(__file__).resolve().parent
    config = here.parent / "config.yaml"
    settings = load_settings(str(config) if config.exists() else None)

    rag = RAGPipeline(settings)

    samples = here / "sample_docs"
    print(f"[ingest] {samples}")
    result = rag.ingest([str(samples)])
    print(f"  -> {result.documents} docs, {result.chunks} chunks")
    for err in result.errors:
        print(f"  ! {err}")

    question = "What is the total budget of Project Apollo and who is the lead engineer?"
    print(f"\n[query] {question}")
    answer = rag.query(question)
    print(f"[answer] {answer.answer}")
    for i, s in enumerate(answer.sources, 1):
        print(f"  [{i}] {s.metadata.get('filename', s.source)}  (score={s.score:.3f})")

    target = samples / "project_apollo.txt"
    print(f"\n[summarize] {target.name}")
    summary = rag.summarize(str(target), max_length=80)
    print(f"[summary] {summary.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
