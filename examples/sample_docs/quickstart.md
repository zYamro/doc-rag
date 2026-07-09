# DocRAG Quickstart

This sample document demonstrates ingesting Markdown into DocRAG.

## Installation

Install the core package, then optionally add the embeddings extra for
higher-quality local semantic vectors:

```bash
pip install -e ".[embeddings]"
```

## Configuration

Copy the example config and fill in your OpenAI-compatible LLM endpoint.
Remember: the LLM is used only for generation. Vectorization is done by a
separate embedding backend that you choose in `config.yaml`.

## Asking questions

After ingesting documents, ask questions with:

```bash
docrag ask "What is the budget of Project Apollo?"
```

The CLI retrieves the most relevant chunks and sends them as context to the
LLM, then prints the answer along with the source citations.
