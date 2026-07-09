# DocRAG

> 一个轻量、可插拔的 **RAG（检索增强生成）** 工具包：把文档向量化并存入向量数据库，再用任意 **OpenAI 兼容（chat-completion）大语言模型** 对文档进行智能问答、摘要与处理。

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 设计要点

DocRAG 明确区分两件事：

| 能力 | 实现方式 |
| --- | --- |
| **向量化（embedding）** | 独立、可插拔的 embedding 后端，**不依赖** LLM API |
| **智能处理（生成）** | 调用 OpenAI 兼容的 **传统语言模型**（chat completions） |

> ⚠️ 如果你的 LLM API 是**传统语言模型而非专用向量化模型**（即只提供 `/chat/completions`，不提供 `/embeddings`），DocRAG 正是为此设计：向量化由独立的 embedding 后端完成，LLM API 只负责生成。

### 向量化后端（三选一，可随时切换）

- **`hashing`**（默认，零依赖）：基于带符号特征哈希（hashing trick）的稠密向量，开箱即用、无需下载模型，适合离线与快速体验。
- **`sentence-transformers`**（推荐，高质量）：本地语义向量模型（如 `all-MiniLM-L6-v2`、`BAAI/bge-small-zh-v1.5`），召回质量最佳。
- **`api`**：调用**单独的** OpenAI 兼容 `/embeddings` 端点（仅在 you 拥有专用向量化模型时使用）。

### 向量数据库

- **`chroma`**（推荐）：ChromaDB 本地持久化向量库。
- **`numpy`**（内置兜底）：基于 NumPy 的本地向量库，零额外依赖，永远可用。

---

## 功能特性

- 📄 **多格式文档加载**：TXT / Markdown / PDF / DOCX / HTML
- ✂️ **智能分块**：递归字符切分（默认）/ token 切分，支持重叠
- 🔌 **可插拔架构**：embedding 后端、向量库均可配置切换
- 💬 **RAG 问答**：检索相关片段 → 拼接上下文 → LLM 生成带引用的回答
- 📝 **文档摘要** 与自定义 Prompt 处理
- 🖥️ **双前端**：命令行（CLI） + REST API（FastAPI）
- ⚙️ **灵活配置**：YAML 配置文件 + `.env` 环境变量 + `${VAR}` 展开

---

## 快速开始

### 1. 安装

```bash
git clone https://github.com/zYamro/doc-rag.git
cd doc-rag

# 核心依赖（轻量）
pip install -e .

# 可选：高质量本地语义向量
pip install -e ".[embeddings]"
# 可选：生产级向量数据库
pip install -e ".[chroma]"
# 一次装齐
pip install -e ".[all]"
```

### 2. 配置

```bash
cp .env.example .env          # 填入 LLM API 的 base_url / api_key / model
cp config.example.yaml config.yaml   # 按需调整 embedding / 向量库 / 分块参数
```

`.env` 示例：

```dotenv
DOCRAG_LLM_BASE_URL=https://api.openai.com/v1
DOCRAG_LLM_API_KEY=sk-xxxx
DOCRAG_LLM_MODEL=gpt-4o-mini
```

`config.yaml` 关键片段：

```yaml
llm:
  base_url: "${DOCRAG_LLM_BASE_URL}"
  api_key: "${DOCRAG_LLM_API_KEY}"
  model: "${DOCRAG_LLM_MODEL}"

embedding:
  backend: "sentence-transformers"   # 或 "hashing" / "api"
  model: "all-MiniLM-L6-v2"

vector_store:
  type: "chroma"
  path: "./data/vectorstore"
```

> 兼容任何 OpenAI 格式的服务：OpenAI 官方、DeepSeek、Moonshot、智谱 GLM、本地 vLLM/Ollama（OpenAI 兼容模式）、OneAPI 等，只需修改 `base_url` 与 `model`。

### 3. 命令行使用

```bash
# 入库文档（支持多文件、目录、通配符）
docrag ingest ./docs/*.pdf ./notes/

# 基于文档库问答
docrag ask "这份项目的主要目标是什么？"

# 摘要单个文档
docrag summarize ./docs/report.pdf

# 查看已入库来源、清空库
docrag sources
docrag clear

# 启动 REST API 服务
docrag serve --host 0.0.0.0 --port 8000
```

### 4. REST API

```bash
# 入库
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["./docs/manual.md"]}'

# 问答
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "如何重置密码？", "top_k": 5}'
```

启动后访问 `http://localhost:8000/docs` 查看交互式 API 文档。

### 5. 作为库使用

```python
from docrag.config import load_settings
from docrag.pipeline import RAGPipeline

settings = load_settings("config.yaml")
rag = RAGPipeline(settings)

rag.ingest(["./docs/report.pdf", "./docs/notes.md"])
result = rag.query("项目预算是多少？")
print(result.answer)
for s in result.sources:
    print(f"  - {s.source} (score={s.score:.3f})")
```

---

## 配置项一览

| 配置块 | 字段 | 说明 |
| --- | --- | --- |
| `llm` | `base_url` / `api_key` / `model` | OpenAI 兼容端点（传统 LM） |
| | `temperature` / `max_tokens` / `timeout` | 生成参数 |
| | `extra_headers` | 透传自定义请求头 |
| `embedding` | `backend` | `hashing` / `sentence-transformers` / `api` |
| | `model` / `dim` / `normalize` / `batch_size` | 向量化参数 |
| | `base_url` / `api_key` | 仅 `backend=api` 时使用 |
| `vector_store` | `type` | `chroma` / `numpy` |
| | `path` / `collection` | 持久化路径与集合名 |
| `chunking` | `strategy` / `chunk_size` / `overlap` / `separators` | 分块策略 |
| `retrieval` | `top_k` / `min_score` | 检索参数 |

---

## 项目结构

```
doc-rag/
├── src/docrag/
│   ├── config.py        # 配置加载（YAML + env + ${VAR} 展开）
│   ├── llm.py           # OpenAI 兼容聊天客户端（仅生成）
│   ├── embeddings.py    # 可插拔向量化后端
│   ├── loaders.py       # 多格式文档加载
│   ├── chunking.py      # 文档分块
│   ├── store.py         # 向量库封装（chroma + numpy 兜底）
│   ├── pipeline.py      # RAG 编排
│   ├── cli.py           # 命令行
│   └── api/server.py    # FastAPI 服务
├── tests/               # 单元 + 集成测试
├── examples/            # 示例文档与用法
├── config.example.yaml
├── pyproject.toml
└── README.md
```

## 测试

```bash
pip install -e ".[dev]"
pytest
```

测试使用零依赖的 `hashing` 后端与内存向量库，并 mock LLM 调用，无需真实 API Key 即可运行。

## 许可证

[MIT](LICENSE)
