"""Command-line interface for DocRAG."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from .config import load_settings


def _build_pipeline(config: str | None):
    settings = load_settings(config)
    from .pipeline import RAGPipeline

    return RAGPipeline(settings)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--config",
    "config",
    type=click.Path(dir_okay=False),
    default=None,
    envvar="DOCRAG_CONFIG",
    help="Path to config.yaml (default: ./config.yaml).",
)
@click.pass_context
def main(ctx: click.Context, config: str | None) -> None:
    """DocRAG - vectorize documents and query them with an OpenAI-compatible LLM."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = config


@main.command()
@click.argument("paths", nargs=-1, required=True)
@click.option("-r", "--recursive", is_flag=True, help="Recurse into directories.")
@click.pass_context
def ingest(ctx: click.Context, paths: tuple[str, ...], recursive: bool) -> None:
    """Load, chunk, embed, and store documents."""
    rag = _build_pipeline(ctx.obj["config"])
    result = rag.ingest(list(paths), recursive=recursive)
    click.echo(
        f"Ingested {result.documents} document(s) -> {result.chunks} chunk(s)."
    )
    for src in result.sources:
        click.echo(f"  + {src}")
    for err in result.errors:
        click.echo(f"  ! {err}", err=True)


@main.command()
@click.argument("question")
@click.option("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
@click.option("--min-score", type=float, default=None, help="Min similarity score.")
@click.option("--stream", is_flag=True, help="Stream the answer token-by-token.")
@click.pass_context
def ask(ctx: click.Context, question: str, top_k: int | None, min_score: float | None, stream: bool) -> None:
    """Ask a question over the ingested knowledge base."""
    rag = _build_pipeline(ctx.obj["config"])
    if stream:
        for delta in rag.query_stream(question, top_k=top_k, min_score=min_score):
            click.echo(delta, nl=False)
        click.echo("")
        return
    result = rag.query(question, top_k=top_k, min_score=min_score)
    click.echo(result.answer)
    if result.sources:
        click.echo("")
        click.secho("Sources:", fg="cyan")
        for i, s in enumerate(result.sources, 1):
            label = s.metadata.get("filename") or s.source
            click.echo(f"  [{i}] {label}  (score={s.score:.3f})")


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--max-length", type=int, default=512, help="Target summary length (words).")
@click.pass_context
def summarize(ctx: click.Context, path: str, max_length: int) -> None:
    """Summarize a single document with the LLM."""
    rag = _build_pipeline(ctx.obj["config"])
    result = rag.summarize(path, max_length=max_length)
    click.echo(result.summary)


@main.command()
@click.argument("instruction")
@click.option("--question", default=None, help="Optional retrieval query.")
@click.option("--top-k", type=int, default=None)
@click.pass_context
def process(ctx: click.Context, instruction: str, question: str | None, top_k: int | None) -> None:
    """Run a custom instruction over retrieved context."""
    rag = _build_pipeline(ctx.obj["config"])
    result = rag.process(instruction, question=question, top_k=top_k)
    click.echo(result.answer)
    if result.sources:
        click.echo("")
        click.secho("Sources:", fg="cyan")
        for i, s in enumerate(result.sources, 1):
            label = s.metadata.get("filename") or s.source
            click.echo(f"  [{i}] {label}  (score={s.score:.3f})")


@main.command("sources")
@click.pass_context
def sources_cmd(ctx: click.Context) -> None:
    """List ingested document sources."""
    rag = _build_pipeline(ctx.obj["config"])
    srcs = rag.list_sources()
    click.echo(f"{len(srcs)} source(s):")
    for s in srcs:
        click.echo(f"  - {s}")


@main.command("count")
@click.pass_context
def count_cmd(ctx: click.Context) -> None:
    """Show the total number of stored chunks."""
    rag = _build_pipeline(ctx.obj["config"])
    click.echo(str(rag.count()))


@main.command("remove")
@click.argument("source")
@click.pass_context
def remove_cmd(ctx: click.Context, source: str) -> None:
    """Remove all chunks for a given source path."""
    rag = _build_pipeline(ctx.obj["config"])
    n = rag.remove_source(source)
    click.echo(f"Removed {n} chunk(s) for {source}.")


@main.command("clear")
@click.confirmation_option(prompt="This will delete ALL vectors. Continue?")
@click.pass_context
def clear_cmd(ctx: click.Context) -> None:
    """Delete the entire vector store contents."""
    rag = _build_pipeline(ctx.obj["config"])
    rag.clear()
    click.echo("Cleared.")


@main.command("info")
@click.pass_context
def info_cmd(ctx: click.Context) -> None:
    """Show effective configuration and backend status."""
    settings = load_settings(ctx.obj["config"])
    click.echo("DocRAG configuration")
    click.echo(f"  LLM:          {settings.llm.base_url}  model={settings.llm.model}")
    click.echo(f"  Embedding:    backend={settings.embedding.backend}  model={settings.embedding.model}  dim={settings.embedding.dim}")
    click.echo(f"  Vector store: type={settings.vector_store.type}  path={settings.vector_store.path}")
    click.echo(f"  Chunking:     strategy={settings.chunking.strategy}  size={settings.chunking.chunk_size}  overlap={settings.chunking.overlap}")
    click.echo(f"  Retrieval:    top_k={settings.retrieval.top_k}  min_score={settings.retrieval.min_score}")

    # report backend availability
    notes = []
    try:
        import chromadb  # noqa: F401
    except ImportError:
        if settings.vector_store.type == "chroma":
            notes.append("chromadb not installed -> will fall back to NumPy store")
    if settings.embedding.backend == "sentence-transformers":
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            notes.append("sentence-transformers not installed -> set backend='hashing'")
    if notes:
        click.echo("")
        click.secho("Notes:", fg="yellow")
        for n in notes:
            click.echo(f"  - {n}")


@main.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True, type=int)
@click.pass_context
def serve_cmd(ctx: click.Context, host: str, port: int) -> None:
    """Start the REST API server (FastAPI / uvicorn)."""
    import uvicorn

    settings = load_settings(ctx.obj["config"])
    # pass config path to the server via env so it reloads identically
    import os

    if ctx.obj["config"]:
        os.environ["DOCRAG_CONFIG"] = str(Path(ctx.obj["config"]).resolve())
    click.echo(f"Serving DocRAG API on http://{host}:{port}  (docs at /docs)")
    uvicorn.run(
        "docrag.api.server:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":  # pragma: no cover
    main()
