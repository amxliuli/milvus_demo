# Milvus RAG Learning Demo

基于 **FastAPI + loguru + Milvus（pymilvus）+ uv + Python 3.12** 的 Milvus 学习与 RAG 入门项目，作者：`amx`，当前版本：`0.1.0`。

项目目标有两个：

1. 用一套可运行、可调试、带完整接口文档的 Demo，尽量覆盖 Milvus 的核心知识点；
2. 跑通一个从文档入库、切片、向量化、混合检索到 RAG 问答的完整链路，为后续搭建生产级 RAG 系统打基础。

默认使用 **Milvus Lite**（本地文件，无需 Docker、无需下载模型），开箱即可运行；同时提供 **Milvus Standalone** 的 Docker Compose 配置，用于体验分区、别名、HNSW、compact 等完整能力。

---

## 目录

- [功能特性](#功能特性)
- [技术栈](#技术栈)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [数据模型与索引设计](#数据模型与索引设计)
- [RAG 流程说明](#rag-流程说明)
- [API 接口概览](#api-接口概览)
- [学习路线图](#学习路线图)
- [Milvus Lite 与 Standalone](#milvus-lite-与-standalone)
- [接入真实 Embedding 与 LLM](#接入真实-embedding-与-llm)
- [pymilvus ORM 示例](#pymilvus-orm-示例)
- [日志、中间件与错误处理](#日志中间件与错误处理)
- [项目结构](#项目结构)
- [测试与代码质量](#测试与代码质量)
- [已知边界与常见问题](#已知边界与常见问题)
- [后续进阶方向](#后续进阶方向)

---

## 功能特性

### Milvus 知识点覆盖

- **连接与运行模式**：Milvus Lite 本地文件与 Standalone 远程连接；启动时自动探测版本与能力矩阵。
- **Collection 与 Schema**：`VARCHAR` 业务主键、`INT64`、`ARRAY<VARCHAR>`、`JSON`、`FLOAT_VECTOR`、`SPARSE_FLOAT_VECTOR`、动态字段 `enable_dynamic_field`。
- **BM25 Function**：文本字段开启 analyzer，插入时由 Milvus 自动生成稀疏向量，无需手写 sparse 数据。
- **索引管理**：`AUTOINDEX`、`FLAT`、`IVF_FLAT`，以及 Standalone 下的 `HNSW`、`IVF_SQ8` 等；支持自定义索引的创建、查看、删除与替换。
- **度量类型**：`COSINE`、`IP`、`L2`，以及不同索引对应的搜索参数 `ef`、`nprobe`。
- **Collection 生命周期**：`load`、`release`、`flush`、`compact`、`drop`。
- **记录操作**：单条/批量 `insert`、`upsert`、按主键 `get`、按条件 `query`、`count(*)`、按 `ids` 或 `filter` 删除。
- **过滤表达式**：比较运算、`in` / `not in`、`like`、`and` / `or`、`ARRAY_CONTAINS`、JSON 下标 `meta["key"]`、动态字段过滤。
- **向量检索**：稠密向量 ANN 检索、标量预过滤、`output_fields`、`offset` 分页、范围检索（`radius` + `range_filter`）。
- **全文检索**：BM25 稀疏向量检索。
- **混合检索**：dense + BM25 双路召回，支持 `RRFRanker` 与 `WeightedRanker`。
- **分区与别名**：分区 CRUD、分区 load/release；别名创建、修改、删除与蓝绿切换（Standalone 专属，Lite 下返回 HTTP 501 并提示）。
- **ORM 风格 API**：独立脚本演示 `connections`、`Collection`、`FieldSchema`、`auto_id`、`FLAT`、`L2` 等传统用法。

### RAG 实战能力

- JSON 提交文档、上传 `.txt` / `.md` 文件、一键导入内置示例文档。
- 按段落/句子边界切分文本，支持块大小与重叠长度配置。
- 同一 `doc_id` 重新入库时先删除旧切片再写入新切片，避免脏数据残留。
- 文档列表、文档详情（查看全部切片）、按 `doc_id` 删除文档。
- 检索模式支持 `dense`、`bm25`、`hybrid`，默认混合检索 + RRF 融合。
- 支持按 `category`、`source` 预过滤与 `min_score` 阈值过滤。
- 构建带引用编号 `[1] [2]` 的 Prompt，返回 `contexts`、`prompt`、`search_meta` 便于观察中间过程。
- 对接任意 OpenAI 兼容的 `/embeddings` 与 `/chat/completions` 接口（OpenAI、DeepSeek、Ollama、vLLM 等）。
- 未配置 LLM 或调用失败时自动降级为 `retrieval_only` 检索摘要；集合不具备 BM25 能力时混合检索自动降级为 dense。

### 工程化能力

- FastAPI 应用工厂 + lifespan 管理 Embedding、Milvus、LLM 资源。
- loguru 统一日志：控制台 + 文件轮转，并接管 uvicorn / pymilvus 标准库日志。
- 请求上下文中间件：生成 `X-Request-ID`、记录 `X-Process-Time-Ms`、访问日志自动绑定请求 ID。
- 统一错误响应结构，将业务异常、参数校验异常、Milvus 异常与未知异常转换为一致的 JSON。
- pydantic-settings 集中配置，支持 `.env` 与大小写不敏感的环境变量。
- 内置学习路线图、过滤示例、curl 示例与动手练习题接口。
- pytest 测试覆盖集合、记录、检索、索引、RAG、降级逻辑与环境变量兼容。

---

## 技术栈

| 类别 | 技术 | 说明 |
| --- | --- | --- |
| 语言 | Python 3.12 | 项目要求 `>=3.12,<3.13` |
| 项目管理 | uv | 依赖管理与脚本运行，锁文件为 `uv.lock` |
| Web 框架 | FastAPI + uvicorn | 自动生成 Swagger / ReDoc 文档 |
| 日志 | loguru | 统一日志格式、文件轮转、标准库日志接管 |
| 向量数据库 | Milvus + pymilvus | 默认 Milvus Lite；可选 Standalone v2.6.15 |
| 配置 | pydantic-settings | 读取 `.env` 与环境变量并做校验 |
| HTTP 客户端 | httpx | 调用 OpenAI 兼容的 Embedding / LLM 接口 |
| 数值计算 | numpy | 向量计算与归一化 |
| 测试 | pytest | 接口、服务、兼容性测试 |
| 代码检查 | ruff | lint 与导入排序 |
| 容器编排 | Docker Compose | 启动 etcd + MinIO + Milvus Standalone |

固定依赖版本说明：

- `pymilvus>=2.5.14,<2.6.0` 与 `milvus-lite==2.5.1` 在 macOS 12 / x86_64 上有可用 wheel；
- `setuptools>=69,<81`：`milvus-lite 2.5.1` 内部依赖 `pkg_resources`，新版 setuptools 已移除该模块。

---

## 系统架构

```mermaid
flowchart LR
    C[客户端 / Swagger] --> API[FastAPI 路由层]
    API --> MW[RequestContextMiddleware]
    MW --> SVC[MilvusService]
    MW --> RAG[RagService]
    RAG --> EMB[EmbeddingProvider]
    RAG --> LLM[LLMService]
    RAG --> SVC
    EMB --> Hash[HashEmbedding 离线]
    EMB --> OAI[OpenAI 兼容 /embeddings]
    LLM --> Chat[OpenAI 兼容 /chat/completions]
    SVC --> LITE[(Milvus Lite 本地文件)]
    SVC --> SA[(Milvus Standalone 19530)]
```

请求链路：

1. 中间件为每个请求生成 `request_id`，绑定日志上下文并记录耗时。
2. 路由层只负责参数校验与响应模型，业务逻辑位于 `MilvusService` 与 `RagService`。
3. 检索请求经 `EmbeddingProvider` 转为稠密向量，或者直接使用文本交给 Milvus BM25 分析器。
4. Milvus 返回的结果统一由 `to_plain()` 归一化为普通 Python 对象后再序列化响应。
5. 所有异常统一转换为 `{"error": {"code", "message", "details"}}` 结构。

---

## 快速开始

### 环境要求

- Python 3.12
- uv（[安装文档](https://docs.astral.sh/uv/)）
- 默认模式无需 Docker；使用 Standalone 时需要 Docker Desktop

### 1. 获取代码并安装依赖

```bash
git clone https://github.com/amxliuli/milvus_demo.git
cd milvus_demo
uv sync
```

### 2. 可选：创建配置文件

```bash
cp .env.example .env
```

所有配置都有默认值，不创建 `.env` 也可以直接运行。

### 3. 导入示例文档（可选）

```bash
uv run python -m scripts.seed_demo
```

脚本会向默认集合写入 7 篇内置文档（共 9 个切片），主题覆盖 Milvus、RAG、FastAPI、uv、loguru 等。也可以启动服务后调用 `POST /api/v1/rag/documents/seed`，效果一致且支持重复执行。

### 4. 启动服务

```bash
# 使用 .env 中的 HOST / PORT 启动，并开启热重载
uv run python -m scripts.run_server --reload
```

或者直接使用 uvicorn（此时 `HOST` / `PORT` 以命令行参数为准）：

```bash
uv run uvicorn app.main:app --reload
```

启动后可访问：

- Swagger UI：<http://127.0.0.1:8000/docs>
- ReDoc：<http://127.0.0.1:8000/redoc>
- 应用入口：<http://127.0.0.1:8000/>
- 健康检查：<http://127.0.0.1:8000/api/v1/health>
- Milvus 能力信息：<http://127.0.0.1:8000/api/v1/milvus/info>
- 学习路线：<http://127.0.0.1:8000/api/v1/learning/roadmap>

首次启动会自动创建：

- Milvus Lite 数据库文件：`./data/milvus_demo.db`
- 默认集合：`knowledge_chunks`（Schema + 索引 + load）
- 日志文件：`./logs/app.log`

### 5. 快速体验

```bash
# 查看运行模式与能力矩阵
curl -s http://127.0.0.1:8000/api/v1/milvus/info | python3 -m json.tool

# 导入 7 篇示例文档
curl -s -X POST http://127.0.0.1:8000/api/v1/rag/documents/seed | python3 -m json.tool

# 混合检索 + RAG 问答（未配置 LLM 时返回检索摘要）
curl -s -X POST http://127.0.0.1:8000/api/v1/rag/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Milvus 的混合检索用什么融合排序器？", "top_k": 3}' \
  | python3 -m json.tool
```

### 常用脚本

| 命令 | 作用 |
| --- | --- |
| `uv run python -m scripts.seed_demo` | 不启动服务，直接导入内置示例文档 |
| `uv run python -m scripts.run_server [--reload]` | 读取 `.env` 的 `HOST` / `PORT` 启动服务 |
| `uv run python -m scripts.orm_basics` | 运行 pymilvus ORM 风格示例（独立数据文件） |
| `uv run pytest -q` | 运行全部测试 |
| `uv run ruff check .` | 代码静态检查 |

> 说明：学习路线图、过滤示例、curl 示例与练习题没有写成静态文档，而是内置在 `/api/v1/learning/*` 接口中，方便在 Swagger 中边调接口边对照知识点。

---

## 配置说明

所有配置项在 [`.env.example`](.env.example) 中有示例，均支持通过环境变量覆盖。

### 应用

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `APP_NAME` | `Milvus RAG Learning Demo` | 应用名称 |
| `HOST` | `127.0.0.1` | 监听地址（`scripts.run_server` 使用） |
| `PORT` | `8000` | 监听端口 |
| `LOG_LEVEL` | `INFO` | 日志级别：`TRACE` / `DEBUG` / `INFO` / `SUCCESS` / `WARNING` / `ERROR` / `CRITICAL` |
| `LOG_DIR` | `logs` | 日志目录 |
| `LOG_TO_FILE` | `true` | 是否写入文件日志 |
| `LOG_ROTATION` | `10 MB` | 单个日志文件轮转大小 |
| `LOG_RETENTION` | `7 days` | 日志保留时间 |

### Milvus

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MILVUS_URI` | `./data/milvus_demo.db` | 本地路径使用 Milvus Lite；`http://localhost:19530` 使用 Standalone |
| `MILVUS_TOKEN` | 空 | 远程 Milvus 的认证 Token（如启用鉴权） |
| `MILVUS_DB_NAME` | 空 | 远程 Milvus 的数据库名 |
| `COLLECTION_NAME` | `knowledge_chunks` | 默认集合名，必须以字母或下划线开头，只含字母、数字、下划线 |
| `AUTO_CREATE_COLLECTION` | `true` | 启动时自动检查并创建默认集合 |
| `DEFAULT_METRIC_TYPE` | `COSINE` | 默认稠密向量度量：`COSINE` / `IP` / `L2` |
| `DEFAULT_INDEX_TYPE` | `AUTOINDEX` | 默认稠密索引类型；Lite 仅支持 `AUTOINDEX` / `FLAT` / `IVF_FLAT` |
| `BM25_ANALYZER` | `chinese` | BM25 分词器：`standard` / `english` / `chinese` |

### Embedding

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `EMBEDDING_PROVIDER` | `hash` | `hash` 为离线哈希词袋向量；`openai_compatible` 调用远程 `/embeddings` |
| `EMBEDDING_DIM` | `256` | 向量维度，范围 8~4096；必须与集合维度一致 |
| `EMBEDDING_BATCH_SIZE` | `32` | 调用远程 Embedding 时每批文本数量 |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding 模型名（仅 `openai_compatible` 使用） |
| `EMBEDDING_API_BASE` | `https://api.openai.com/v1` | OpenAI 兼容接口地址 |
| `EMBEDDING_API_KEY` | 空 | Embedding 服务密钥 |
| `EMBEDDING_TIMEOUT` | `30` | 请求超时时间（秒） |
| `EMBEDDING_SEND_DIMENSIONS` | `false` | 是否在请求中携带 `dimensions` 参数（`text-embedding-3-*` 支持） |

### RAG

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHUNK_SIZE` | `500` | 切片最大字符数（100~4000） |
| `CHUNK_OVERLAP` | `80` | 相邻切片重叠字符数，必须小于 `CHUNK_SIZE` |
| `RAG_TOP_K` | `4` | RAG 最终保留的上下文数量（1~20） |
| `RAG_CANDIDATE_K` | `12` | RAG 召回候选数量，必须大于等于 `RAG_TOP_K` |
| `RAG_MAX_CONTEXT_CHARS` | `4000` | 拼接进 Prompt 的上下文最大总字符数 |

### LLM（可选）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_API_BASE` | `https://api.openai.com/v1` | OpenAI 兼容的 `/chat/completions` 地址 |
| `LLM_API_KEY` | 空 | 未配置时 `/rag/ask` 自动降级为 `retrieval_only`；本地 Ollama/vLLM 可填任意非空占位符 |
| `LLM_MODEL` | `gpt-4o-mini` | 对话模型名 |
| `LLM_TIMEOUT` | `60` | 请求超时时间（秒） |
| `LLM_TEMPERATURE` | `0.2` | 采样温度（0~2） |

---

## 数据模型与索引设计

### 主集合 Schema

默认集合 `knowledge_chunks` 由 [`app/db/schema.py`](app/db/schema.py) 统一构建：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | `VARCHAR(128)`，主键 | 业务主键，格式 `doc_id:chunk_index`，`auto_id=False` |
| `doc_id` | `VARCHAR(128)` | 逻辑文档 ID，用于按文档聚合、删除与重建 |
| `chunk_index` | `INT64` | 切片在文档内的序号，从 0 开始 |
| `text` | `VARCHAR(65535)` | 切片原文；开启 BM25 时同时作为分词输入（`enable_analyzer=True`） |
| `source` | `VARCHAR(512)` | 来源文件名或 URL |
| `category` | `VARCHAR(64)` | 分类，用于标量过滤 |
| `tags` | `ARRAY<VARCHAR>` | 标签数组，最多 16 个元素，可用 `ARRAY_CONTAINS(tags, "xxx")` 过滤 |
| `meta` | `JSON` | 扩展元数据，可用 `meta["key"]` 过滤 |
| `created_at` | `INT64` | 写入时间戳（Unix 秒） |
| `dense` | `FLOAT_VECTOR(dim=EMBEDDING_DIM)` | 稠密语义向量 |
| `sparse` | `SPARSE_FLOAT_VECTOR` | BM25 稀疏向量，开启 BM25 时由 Function 自动生成 |

集合开启了 `enable_dynamic_field=True`，写入 Schema 之外的字段会保存到 `$meta`，返回结果中通过 `extra` 展示。

### 默认索引

| 索引名 | 字段 | 类型 | 度量 | 说明 |
| --- | --- | --- | --- | --- |
| `dense_idx` | `dense` | `AUTOINDEX`（可配置） | `COSINE`（可配置） | 稠密向量索引；Standalone 可替换为 `HNSW` / `IVF_SQ8` 等 |
| `sparse_bm25_idx` | `sparse` | `SPARSE_INVERTED_INDEX` | `BM25` | 配合 BM25 Function 做全文检索 |

设计要点：

- **业务主键**：`doc_id:chunk_index` 便于按文档精确更新与删除；需要数据库生成自增主键的写法见 `scripts/orm_basics.py`。
- **BM25 Function**：写入时只需提供 `text`，Milvus 自动分词并生成 `sparse` 向量，无需业务代码手动计算稀疏向量。
- **向量维度不可修改**：切换 Embedding 模型或修改 `EMBEDDING_DIM` 后必须删除旧集合并重新创建。
- **一个字段一个索引**：要替换索引类型，需要先 `release`，删除旧索引，再创建新索引并重新 `load`。

---

## RAG 流程说明

### 文档入库

```text
文档文本
  -> 生成/校验 doc_id（未提供时由 source + content 计算生成）
  -> 切分 chunk（按段落/句子边界贪心合并，超长句硬切）
  -> 批量计算 dense 向量
  -> 按 doc_id 删除旧切片（实现文档更新）
  -> 批量写入 Milvus（text 自动生成 BM25 sparse 向量）
```

入库接口支持三种方式：

- `POST /api/v1/rag/documents`：JSON 提交文本，可自定义 `doc_id`、`source`、`category`、`tags`、`meta`、`chunk_size`、`chunk_overlap`。
- `POST /api/v1/rag/documents/upload`：上传文件，支持 `.txt` / `.md` / `.markdown`，UTF-8 编码，文件最大 2MB，文本最多 200,000 字符，标签用中英文逗号分隔。
- `POST /api/v1/rag/documents/seed`：导入 7 篇内置示例文档，可重复执行。

> 说明：上传接口只负责文件校验与读取，同步的 Embedding 与 Milvus 操作通过线程池执行，避免阻塞事件循环。当前不支持 PDF / Word，需要先提取为纯文本。

### 检索增强问答

```text
用户问题
  -> 选择检索模式 dense / bm25 / hybrid（默认 hybrid + RRF）
  -> 依据 category / source 构造预过滤表达式
  -> 召回 candidate_k 条候选
  -> 可选 min_score 阈值过滤
  -> 截取 top_k 条并限制上下文总字符数
  -> 拼接带引用编号 [1] [2] 的 Prompt
  -> 调用 LLM 生成答案（未配置或调用失败时降级为 retrieval_only 摘要）
```

`POST /api/v1/rag/ask` 的响应包含：

| 字段 | 说明 |
| --- | --- |
| `answer` | 最终回答；降级模式下为检索摘要 |
| `answer_source` | `llm` 或 `retrieval_only` |
| `mode` | 实际使用的检索模式 |
| `contexts` | 带 `rank` 引用编号的上下文列表 |
| `search_meta` | 检索参数、metric / ranker 等信息 |
| `prompt` | 实际发送给 LLM 的完整 Prompt（降级模式下为组装好的检索 Prompt） |
| `model` / `usage` | 实际调用的模型与 token 用量（如有） |
| `warning` | 降级或调用失败时的提示 |
| `elapsed_ms` | 请求耗时 |

降级与容错行为：

- 集合没有 BM25 能力时，`hybrid` 自动降级为 `dense` 并返回 `warning`；显式 `mode=bm25` 返回 HTTP 400。
- 未配置 `LLM_API_KEY`、`use_llm=false` 或 LLM 调用失败时，返回 `answer_source=retrieval_only` 的检索摘要。
- 默认 `HashEmbedding` 只具备词面匹配能力；接入真实 Embedding 后才能获得语义召回效果。

---

## API 接口概览

- 统一前缀：`/api/v1`
- 交互文档：`/docs`（Swagger UI）、`/redoc`
- OpenAPI：`/openapi.json`
- OpenAPI 共 35 个路径：34 个在 `/api/v1` 下，另有根路由 `/`（`/docs`、`/redoc`、`/openapi.json` 为文档端点，不计入业务路径）

### 系统

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 健康检查：应用、Milvus 连接状态与默认集合状态 |
| `GET` | `/milvus/info` | Milvus 运行模式、版本、支持的索引类型与能力矩阵 |

### 集合、索引、分区与别名

前缀：`/api/v1/collections`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 列出所有集合 |
| `POST` | `/` | 按标准 Schema 创建集合（建 Schema → 建索引 → load） |
| `GET` | `/{collection_name}` | 查看字段、索引、统计与加载状态 |
| `DELETE` | `/{collection_name}` | 删除集合（不可恢复） |
| `POST` | `/{collection_name}/load` | 加载集合到查询内存 |
| `POST` | `/{collection_name}/release` | 从查询内存释放集合 |
| `POST` | `/{collection_name}/flush` | 手动 flush 增量数据 |
| `POST` | `/{collection_name}/compact` | 手动 compact（Milvus Lite 返回 501） |
| `GET` | `/{collection_name}/indexes` | 列出集合索引及详情 |
| `POST` | `/{collection_name}/indexes` | 创建自定义索引（需先删除旧索引） |
| `GET` | `/{collection_name}/indexes/{index_name}` | 查看单个索引详情 |
| `DELETE` | `/{collection_name}/indexes/{index_name}` | 删除索引 |
| `GET` | `/{collection_name}/partitions` | 列出分区（Standalone） |
| `POST` | `/{collection_name}/partitions` | 创建分区（Standalone） |
| `DELETE` | `/{collection_name}/partitions/{partition_name}` | 删除分区（Standalone） |
| `POST` | `/{collection_name}/partitions/load` | 加载分区（Standalone） |
| `POST` | `/{collection_name}/partitions/release` | 释放分区（Standalone） |
| `GET` | `/{collection_name}/aliases` | 列出别名（Standalone） |
| `POST` | `/{collection_name}/aliases` | 创建别名（Standalone） |
| `PUT` | `/{collection_name}/aliases/{alias}` | 修改别名指向，实现蓝绿切换（Standalone） |
| `DELETE` | `/{collection_name}/aliases/{alias}` | 删除别名（Standalone） |

### 记录写入与标量查询

前缀：`/api/v1/collections/{collection_name}/records`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/` | insert 单条记录；服务端自动完成 `text -> dense` 向量化 |
| `POST` | `/batch` | insert 批量记录（内部按 64 条分片） |
| `PUT` | `/` | upsert 单条记录（整行覆盖或新增） |
| `GET` | `/{record_id}` | 按主键 get 单条记录 |
| `DELETE` | `/{record_id}` | 按主键删除单条记录 |
| `POST` | `/query` | 按过滤表达式查询 |
| `POST` | `/count` | 按过滤表达式计数 |
| `POST` | `/delete` | 按 `ids` 或 `filter` 批量删除（二选一） |

过滤表达式示例可通过 `GET /api/v1/learning/filters` 获取，覆盖字符串比较、`in`、`like`、`ARRAY_CONTAINS`、JSON 下标、逻辑组合、动态字段等 12 类示例。

### 检索

前缀：`/api/v1/search`，三个接口均支持可选的 `collection_name` 查询参数（默认使用 `COLLECTION_NAME`）。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/vector` | 稠密向量检索，支持 `filter`、`output_fields`、`offset`、`ef`、`nprobe`、范围检索 |
| `POST` | `/keyword` | BM25 全文检索（稀疏向量） |
| `POST` | `/hybrid` | 混合检索：dense + BM25，支持 `rrf` / `weighted` 融合 |

检索请求通用字段：`query`、`top_k`、`filter`、`output_fields`。

混合检索额外字段：

- `ranker`：`rrf`（默认）或 `weighted`
- `dense_weight`：`weighted` 下稠密向量权重，稀疏权重为 `1 - dense_weight`
- `rrf_k`：RRF 平滑常数，默认 60
- `candidate_k`：每路召回的候选数量，必须大于等于 `top_k`

每个命中结果包含 `id`、`score`、`score_type`（`cosine` / `ip` / `l2` / `bm25` / `rrf` / `weighted`）、`text`、`doc_id`、`chunk_index`、`source`、`category`、`tags`、`meta`、`created_at`、`extra`。

### RAG

前缀：`/api/v1/rag`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/documents` | JSON 提交文档并入库 |
| `POST` | `/documents/upload` | 上传 `.txt` / `.md` 文件并入库 |
| `POST` | `/documents/seed` | 导入 7 篇内置示例文档 |
| `GET` | `/documents` | 查看已入库文档列表，可按 `category` 过滤 |
| `GET` | `/documents/{doc_id}` | 查看某篇文档的全部切片 |
| `DELETE` | `/documents/{doc_id}` | 删除文档及其全部切片 |
| `POST` | `/ask` | RAG 问答：检索 + Prompt 构建 + LLM（可选） |

### 学习指南

前缀：`/api/v1/learning`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/roadmap` | 10 个学习模块，包含目标、知识点、关键 API、对应接口与练习 |
| `GET` | `/filters` | 12 条标量过滤表达式示例 |
| `GET` | `/examples` | curl 快速上手示例 |
| `GET` | `/exercises` | 动手练习题 |

---

## 学习路线图

`GET /api/v1/learning/roadmap` 返回的 10 个模块：

| 模块 | 主题 | 核心内容 |
| --- | --- | --- |
| 1 | 运行模式与连接 | Milvus Lite 与 Standalone 区别、`MilvusClient` 连接、lifespan 资源管理 |
| 2 | Collection 与 Schema | 字段类型、主键策略、动态字段、ARRAY/JSON、BM25 Function |
| 3 | 索引、加载与搜索参数 | `AUTOINDEX` / `FLAT` / `IVF_FLAT` / `HNSW`、度量类型、load/release、`ef` / `nprobe` |
| 4 | 写入、更新与删除 | insert / upsert / delete 语义、主键设计、flush、compact、consistency level |
| 5 | 标量查询与过滤表达式 | query / get / count、`like`、`in`、`ARRAY_CONTAINS`、JSON 下标 |
| 6 | 向量检索进阶 | 语义检索、预过滤、`output_fields`、`offset`、范围检索 |
| 7 | BM25 全文检索与混合检索 | BM25 稀疏向量、`hybrid_search`、RRF、WeightedRanker |
| 8 | 分区与别名（Standalone） | 分区读写、load/release、别名蓝绿切换、Lite 能力边界 |
| 9 | RAG 实战 | 切分、向量化、召回、Prompt、引用、降级、返回字段观察 |
| 10 | 生产化与进阶方向 | 真实 Embedding、rerank、多租户、监控、安全、评估 |

推荐学习方式：

1. 打开 `/docs`，先调用 `GET /api/v1/milvus/info` 了解当前模式与能力；
2. 调用 `POST /api/v1/rag/documents/seed` 准备数据；
3. 按 `/learning/roadmap` 中每个模块的 `endpoints` 列表逐个调用；
4. 对照 `GET /api/v1/learning/filters`、`/examples`、`/exercises` 做练习；
5. 切换到 Standalone 后再完成分区、别名、HNSW 等模块。

---

## Milvus Lite 与 Standalone

### 能力对比

| 能力 | Milvus Lite | Milvus Standalone |
| --- | --- | --- |
| 部署方式 | 嵌入式本地文件 | etcd + MinIO + Milvus 容器 |
| 运行要求 | 无 Docker、无外部依赖 | Docker Desktop |
| 本地数据 | `./data/milvus_demo.db` | `./volumes/` 下的持久化卷 |
| 稠密索引 | `AUTOINDEX` / `FLAT` / `IVF_FLAT` | 支持 `HNSW`、`IVF_SQ8`、`IVF_PQ`、`SCANN`、`DISKANN` 等 |
| BM25 全文检索 | 支持 | 支持 |
| 混合检索 | 支持 | 支持 |
| 分区 | 不支持（HTTP 501） | 支持 |
| 别名 | 不支持（HTTP 501） | 支持 |
| compact | 不支持（HTTP 501） | 支持 |
| release 后检索 | 会自动按需加载 | 返回 `collection_not_loaded`，需要重新 load |
| 适用场景 | 学习、原型、本地开发 | 完整体验与接近生产的环境 |

### 启动 Standalone

```bash
docker compose up -d
docker compose ps
```

首次启动需要拉取镜像，Milvus 启动较慢，请等待 healthcheck 变为 healthy。compose 包含三个服务：

- `etcd`：`quay.io/coreos/etcd:v3.5.25`
- `minio`：`minio/minio:RELEASE.2024-12-18T13-15-44Z`
- `standalone`：`milvusdb/milvus:v2.6.15`，端口 `19530`（Milvus）与 `9091`（健康检查 / 监控）

停止服务：

```bash
docker compose down
```

数据默认保留在 `./volumes/`，如需彻底清理请执行 `docker compose down` 后手动删除 `volumes/` 目录。

### 切换连接到 Standalone

修改 `.env`：

```dotenv
MILVUS_URI=http://localhost:19530
```

重启服务后访问 `GET /api/v1/milvus/info` 应显示 `standalone_or_cluster` 模式，随后可以：

- 创建分区、加载/释放分区；
- 创建别名并通过 `alter_alias` 做蓝绿切换；
- 删除 `dense_idx` 后创建 `HNSW` 索引并观察 `ef` 对结果的影响；
- 验证 `release_collection` 后检索返回 `collection_not_loaded`，重新 `load` 后恢复；
- 调用 `compact` 合并 segment。

> 注意：切换 Standalone 后如果更换了 `EMBEDDING_DIM` 或 Embedding 模型，需要先删除旧集合并重新创建，再导入数据。

---

## 接入真实 Embedding 与 LLM

### 使用 OpenAI 兼容的 Embedding

修改 `.env`：

```dotenv
EMBEDDING_PROVIDER=openai_compatible
# text-embedding-3-small 默认 1536 维，务必与模型实际输出维度一致
EMBEDDING_DIM=1536
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_API_BASE=https://api.openai.com/v1
EMBEDDING_API_KEY=sk-xxxx
EMBEDDING_BATCH_SIZE=32
EMBEDDING_TIMEOUT=30
EMBEDDING_SEND_DIMENSIONS=false
```

关键步骤：

1. 修改 `EMBEDDING_DIM` 后，必须删除旧集合并重新创建（可以调用 `DELETE /api/v1/collections/knowledge_chunks`，或修改 `COLLECTION_NAME` 使用新集合）；
2. 重启服务，服务启动时会按新维度自动创建集合与索引；
3. 重新导入示例文档或自己的文档；
4. 调用检索与问答接口观察语义召回效果。

常见服务示例：

- OpenAI：`EMBEDDING_API_BASE=https://api.openai.com/v1`
- Ollama：`EMBEDDING_API_BASE=http://localhost:11434/v1`，`EMBEDDING_MODEL` 填本地模型名，`EMBEDDING_API_KEY` 填任意非空占位符（如果服务不校验密钥）
- vLLM / 其他兼容服务：按其实际模型维度设置 `EMBEDDING_DIM`

### 使用 OpenAI 兼容的 LLM

```dotenv
LLM_API_BASE=https://api.openai.com/v1
LLM_API_KEY=sk-xxxx
LLM_MODEL=gpt-4o-mini
LLM_TIMEOUT=60
LLM_TEMPERATURE=0.2
```

- 配置后 `POST /api/v1/rag/ask` 会调用 `/chat/completions`，返回 `answer_source=llm`；
- 未配置 `LLM_API_KEY`、请求中 `use_llm=false` 或调用失败时，自动降级为 `answer_source=retrieval_only` 的检索摘要；
- 响应中的 `prompt` 字段包含实际发送给模型的完整上下文 Prompt，可用于学习与调试。

---

## pymilvus ORM 示例

除了 HTTP 服务中使用的高层 `MilvusClient`，项目还提供了独立脚本 [`scripts/orm_basics.py`](scripts/orm_basics.py)，演示 pymilvus 传统 ORM 风格 API：

```bash
uv run python -m scripts.orm_basics
```

脚本要点：

- 使用独立数据文件 `./data/orm_demo.db`，不会影响主 Demo 的集合；
- 演示 `connections.connect`、`Collection`、`CollectionSchema`、`FieldSchema`、`utility`；
- 演示 `auto_id=True` 自增主键、`FLAT` 索引、`L2` 度量；
- 演示 insert、load、search、query、delete 与清理集合的完整流程；
- 可通过 `ORM_DEMO_URI` 指定其他 Milvus 地址：

```bash
ORM_DEMO_URI=http://localhost:19530 uv run python -m scripts.orm_basics
```

---

## 日志、中间件与错误处理

### 日志

- 使用 loguru 统一输出到控制台与 `LOG_DIR/app.log`；
- 支持文件轮转与保留策略（`LOG_ROTATION`、`LOG_RETENTION`）；
- 通过 `InterceptHandler` 接管 uvicorn、pymilvus 等标准库日志；
- pymilvus 日志级别默认压低，避免大量无效输出；
- 请求上下文自动绑定 `request_id`，便于串联一次请求中的所有日志。

### 请求中间件

`RequestContextMiddleware` 会：

- 为每个请求生成或透传 `X-Request-ID`；
- 在响应头返回 `X-Request-ID` 与 `X-Process-Time-Ms`；
- 记录方法、路径、状态码、耗时等访问日志；
- 出错时在响应头中保留请求 ID，方便排查日志。

### 统一错误结构

所有异常统一返回：

```json
{
  "error": {
    "code": "error_code",
    "message": "错误说明",
    "details": null
  }
}
```

常见 HTTP 状态码与错误码：

- `400`：参数或业务校验失败、`collection_not_loaded`、不支持的操作等
- `404`：集合、文档、记录不存在
- `409`：资源冲突
- `413`：上传文件超过 2MB
- `422`：FastAPI Pydantic 参数校验失败（统一转换为 `validation_error`）
- `501`：当前 Milvus 部署形态不支持（如 Lite 下的分区、别名、compact）
- `502` / `503`：外部 Embedding / LLM / Milvus 服务不可用或连接失败

Milvus 异常会被翻译为更易懂的错误码与提示，例如 `UNIMPLEMENTED` → 501、未加载 → 400 `collection_not_loaded`、gRPC 连接失败 → 503。

---

## 项目结构

```text
milvus_demo/
├── .env.example                 # 配置项模板
├── .gitignore                   # 忽略虚拟环境、本地数据、日志、密钥等
├── .python-version              # Python 3.12
├── pyproject.toml               # 项目与依赖配置
├── uv.lock                      # uv 锁文件
├── docker-compose.yml           # Milvus Standalone（etcd + MinIO + Milvus）
├── app/
│   ├── __init__.py              # 兼容本地 MILVUS_URI 环境变量
│   ├── main.py                  # 应用工厂、lifespan、异常处理、根路由
│   ├── api/
│   │   ├── deps.py              # 依赖注入：Settings / Milvus / Embedding / RAG
│   │   └── v1/
│   │       ├── router.py        # v1 路由汇总
│   │       ├── system.py        # 健康检查、Milvus 信息
│   │       ├── collections.py   # 集合、索引、分区、别名接口
│   │       ├── records.py       # 记录写入与标量查询接口
│   │       ├── search.py        # dense / bm25 / hybrid 检索接口
│   │       ├── rag.py           # 文档入库、管理与问答接口
│   │       └── learning.py      # 学习路线、过滤示例、curl 示例、练习题
│   ├── core/
│   │   ├── config.py            # Settings 配置中心
│   │   ├── logging.py           # loguru 配置与标准库日志接管
│   │   ├── middleware.py        # 请求上下文中间件
│   │   └── exceptions.py        # 业务异常体系
│   ├── db/
│   │   └── schema.py            # Collection Schema 与索引参数构建
│   ├── models/
│   │   ├── collection.py        # 集合 / 索引 / 分区 / 别名请求模型
│   │   ├── record.py            # 记录读写请求模型与校验
│   │   ├── search.py            # 检索请求与响应模型
│   │   ├── rag.py               # RAG 请求与响应模型
│   │   └── common.py            # 统一错误响应模型
│   └── services/
│       ├── milvus_service.py    # Milvus 核心操作封装
│       ├── embedding.py         # HashEmbedding 与 OpenAICompatEmbedding
│       ├── chunking.py          # 文本切分
│       ├── rag_service.py       # RAG 入库、文档管理、问答
│       ├── llm.py               # OpenAI 兼容 LLM 客户端
│       ├── seed_data.py         # 7 篇内置示例文档
│       └── learning_content.py  # 学习路线、过滤示例、curl 示例、练习题内容
├── scripts/
│   ├── seed_demo.py             # 导入示例文档
│   ├── run_server.py            # 读取 .env 的 HOST/PORT 启动服务
│   └── orm_basics.py            # pymilvus ORM 风格示例
└── tests/
    ├── conftest.py              # 测试夹具：临时数据库、TestClient
    ├── helpers.py               # 测试 Settings 构造工具
    ├── test_api_collections.py  # 集合接口与学习路线一致性
    ├── test_api_records.py      # 记录 CRUD、查询、计数、删除
    ├── test_api_search.py       # dense / bm25 / hybrid 检索
    ├── test_api_indexing.py     # 索引与生命周期接口
    ├── test_api_rag.py          # 文档入库、管理与问答
    ├── test_rag_llm_fallback.py # 无 LLM 降级逻辑
    ├── test_chunking.py         # 文本切分
    ├── test_embedding.py        # Hash 与 OpenAI 兼容 Embedding
    └── test_env_compat.py       # .env / 环境变量与别名返回值兼容
```

---

## 测试与代码质量

```bash
# 运行全部测试
uv run pytest -q

# 运行代码检查
uv run ruff check .

# 校验锁文件与安装依赖
uv sync --locked
```

当前测试覆盖：

- 应用根路由、健康检查、默认集合初始化；
- 学习路线中的接口路径与 OpenAPI 实际路径一致性；
- Collection 创建/描述/删除，索引替换与生命周期；
- 记录 insert / batch / upsert / get / query / count / delete；
- dense、BM25、hybrid（RRF 与 Weighted）检索、过滤、分页与范围检索；
- 文档入库（JSON、上传、seed）、文档列表/详情/删除；
- RAG 问答、无 LLM 降级、无 BM25 降级；
- 文本切分边界、Hash Embedding 属性、OpenAI 兼容 Embedding（Mock）；
- `.env` 本地路径、子进程导入环境变量兼容、别名返回值形态兼容。

---

## 已知边界与常见问题

### Milvus Lite 相关

- **不支持分区、别名、compact**：调用对应接口会返回 HTTP 501，并提示切换到 Standalone。
- **索引类型有限**：Lite 仅支持 `AUTOINDEX`、`FLAT`、`IVF_FLAT`；HNSW、IVF_SQ8 等需 Standalone。
- **`describe_collection` 可能不回显 functions**：Lite 下可通过 `bm25_enabled` 字段与 keyword 检索验证 BM25 是否生效。
- **release 后行为不同**：Lite 会自动按需加载，观察不到 released 状态的检索失败；Standalone 下会返回 `collection_not_loaded`。
- **重复主键 insert 行为随部署形态可能不同**：不要依赖 insert 做幂等更新，更新请使用 upsert 或先删后插。
- **空结果查询兼容**：Lite 在删除后查询空结果时可能抛出 `Unsupported data type: 0`，服务层已兼容为空列表。
- **ARRAY 字段返回类型**：pymilvus 在 Lite 下可能返回 protobuf 容器对象，服务层通过 `to_plain()` 统一转换为普通列表。

### Embedding 与 LLM

- **默认 HashEmbedding 不是语义模型**：它基于特征哈希词袋，只做词面匹配，适合离线跑通流程；真实语义检索请切换 `openai_compatible`。
- **修改维度必须重建集合**：`EMBEDDING_DIM` 与集合中 `dense` 字段维度必须一致。
- **LLM 未配置时行为**：`/rag/ask` 返回 `retrieval_only` 摘要，并非报错；配置 `LLM_API_KEY` 后可得到模型生成的回答。
- **Embedding 服务不兼容 `dimensions` 参数**：保持 `EMBEDDING_SEND_DIMENSIONS=false`，并手动设置 `EMBEDDING_DIM`。

### 上传与文档

- 上传仅支持 UTF-8 编码的 `.txt` / `.md` / `.markdown`；
- 单文件最大 2MB，文本最多 200,000 字符；
- 暂不支持 PDF / Word 解析，请先提取为文本；
- 单篇文档切片数没有单独上限，但受 Milvus 单条 `text` 字段 65535 字符限制，过大文本请先拆分。

### Docker Compose 相关

- **首次拉取镜像超时或 `manifest unknown`**：多为 Docker Hub 网络问题或镜像标签不可用。请检查 Docker 代理/镜像加速配置，或先用 `docker images` 确认本地可用镜像后再启动；镜像拉取成功后首次启动仍需等待 Milvus healthcheck 通过。
- **端口占用**：Standalone 使用 `19530`、`9091`，MinIO 使用 `9000`、`9001`。如端口被占用，先停止占用进程或执行 `docker compose down`。
- **查看启动日志**：`docker compose logs -f standalone` 或 `docker logs milvus-standalone --tail 100`。
- **连接失败**：确认 `.env` 中 `MILVUS_URI=http://localhost:19530`，并等待容器健康后再启动应用。

### 环境变量兼容

- pymilvus 2.5 在 import 时会把环境变量 `MILVUS_URI` 当作 ORM 远程地址解析，本地文件路径可能导致导入失败；
- 项目通过 `app/__init__.py` 在导入子模块前将本地路径形式的 `MILVUS_URI` 转存为 `MILVUS_LOCAL_URI`，并由 `Settings` 同时识别两者；
- 因此 `.env` 中的本地路径、终端 `export MILVUS_URI=./data/xxx.db` 以及远程地址均可正常工作。

---

## 后续进阶方向

- 接入真实 Embedding 与 rerank 模型（如 Cross-Encoder），提升召回与排序质量；
- 增加查询改写、相邻切片扩展、上下文去重与压缩；
- 使用 Standalone 的分区键或分区隔离实现多租户，并在所有查询上强制租户过滤；
- 引入 `search_iterator`、游标分页等适合大规模数据的检索方式；
- 建立问答评测集，度量 Recall@K、MRR、答案准确率与引用正确率；
- 增加限流、超时、鉴权、审计日志、Prompt 注入防护与 LLM 输出校验；
- 接入 Prometheus / Grafana 监控 Milvus 与 FastAPI 服务指标；
- 探索 Milvus 集群模式、副本、资源组与备份恢复方案。

---

## 作者与版本

- 作者：amx
- 版本：0.1.0
- 日期：2026-12-31
- 仓库：<https://github.com/amxliuli/milvus_demo>
