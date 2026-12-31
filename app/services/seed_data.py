"""
文件说明：内置示例文档与一键入库逻辑，用于快速体验切片、向量化、BM25 与 RAG 检索。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.models.rag import IngestDocumentRequest, SeedResponse

if TYPE_CHECKING:  # 仅用于类型检查，避免运行期循环导入
    from app.services.rag_service import RagService


SAMPLE_DOCUMENTS: list[dict[str, Any]] = [
    {
        "doc_id": "milvus-intro",
        "source": "milvus_简介.md",
        "category": "milvus",
        "tags": ["milvus", "向量数据库", "基础"],
        "meta": {"level": "入门", "order": 1},
        "content": (
            "Milvus 是一个开源的云原生向量数据库，专为大规模向量相似度检索而设计。"
            "它能够存储、索引和管理由深度学习模型与 Embedding 模型产生的向量数据，"
            "常用于语义搜索、推荐系统、图像检索、问答系统和 RAG（检索增强生成）等场景。\n\n"
            "在 Milvus 的数据模型中，Collection（集合）类似关系数据库中的表，由 Schema 定义字段结构。"
            "每个 Collection 必须有一个主键字段，以及至少一个向量字段。"
            "除了向量字段，还可以定义 VARCHAR、INT64、BOOL、ARRAY、JSON 等标量字段，用于存储原文和业务元数据。\n\n"
            "Milvus 的检索流程可以概括为：创建集合并定义 Schema，为向量字段创建索引，"
            "调用 load 将集合加载到内存，插入数据，然后执行向量检索或标量查询。"
            "检索时可以先通过 filter 做标量过滤，再在过滤后的子集中执行向量相似度搜索。"
        ),
    },
    {
        "doc_id": "milvus-index-metric",
        "source": "milvus_索引与度量.md",
        "category": "milvus",
        "tags": ["索引", "HNSW", "IVF", "度量"],
        "meta": {"level": "进阶", "order": 2},
        "content": (
            "Milvus 的向量索引用于加速近似最近邻（ANN）检索。常见索引包括："
            "FLAT 暴力检索，逐个计算距离，召回率最高但速度慢；"
            "IVF_FLAT 先对向量聚类，再在部分倒排桶中搜索，搜索参数 nprobe 越大召回越高；"
            "HNSW 是基于多层导航小世界图的索引，搜索参数 ef 越大精度越高、延迟也越高；"
            "AUTOINDEX 由 Milvus 自动选择索引类型与参数，适合快速开始。"
            "IVF_SQ8、IVF_PQ 属于量化索引，可以显著降低内存占用，但会损失部分精度。\n\n"
            "向量检索必须指定度量类型（metric type）。COSINE 计算余弦相似度，分数越大越相似，适合文本 Embedding；"
            "IP 计算内积，分数越大越相似；L2 计算欧氏距离，分数越小越相似。"
            "创建索引、执行检索时使用的 metric_type 必须一致，否则会报度量类型不匹配的错误。\n\n"
            "Milvus Lite 是嵌入式轻量版本，适合本地学习与原型验证，仅支持 AUTOINDEX、FLAT、IVF_FLAT 等基础索引；"
            "如需使用 HNSW、IVF_SQ8、分区和别名等完整能力，应使用 Docker 启动 Milvus Standalone。"
        ),
    },
    {
        "doc_id": "milvus-hybrid-partition",
        "source": "milvus_混合检索与分区.md",
        "category": "milvus",
        "tags": ["hybrid_search", "BM25", "分区", "别名"],
        "meta": {"level": "进阶", "order": 3},
        "content": (
            "在 Milvus 2.5 及以上版本中，全文检索与混合检索可以直接在数据库内完成。"
            "为文本字段开启 enable_analyzer 并配置分词器（如 chinese 或 standard），"
            "再通过 BM25 Function 把原始文本自动转换为稀疏向量，即可对稀疏向量字段执行基于 BM25 的关键词检索。\n\n"
            "混合检索（hybrid_search）同时发起多路 ANN 检索。以稠密向量检索和 BM25 稀疏检索为例："
            "稠密检索擅长语义匹配，BM25 擅长关键词与专有名词匹配。Milvus 提供两种融合排序器："
            "RRFRanker（Reciprocal Rank Fusion）只根据各路排名计算融合分数，无需调整权重，常用 k=60；"
            "WeightedRanker 先对各路分数归一化再加权求和，权重之和通常为 1，例如稠密 0.7、稀疏 0.3。\n\n"
            "分区（Partition）是集合内部的逻辑划分，可以按租户、日期或业务线拆分数据，"
            "检索时通过 partition_names 只扫描指定分区，从而缩小搜索范围。"
            "别名（Alias）是指向集合的稳定名称，发布新版本时可以原子地把别名切换到新集合，让业务代码无需修改集合名。"
            "需要注意：分区与别名属于 Standalone 和集群能力，Milvus Lite 不支持。"
        ),
    },
    {
        "doc_id": "fastapi-rag-service",
        "source": "fastapi_构建RAG服务.md",
        "category": "fastapi",
        "tags": ["fastapi", "api", "lifespan"],
        "meta": {"level": "入门", "order": 4},
        "content": (
            "FastAPI 是一个高性能的现代 Python Web 框架，基于 Starlette 与 Pydantic，"
            "天然支持异步、依赖注入和自动生成 OpenAPI 文档。"
            "使用 FastAPI 构建 RAG 服务时，通常用 lifespan 管理 MilvusClient、Embedding 模型与 LLM 客户端等长生命周期资源："
            "应用启动时初始化，应用关闭时释放。\n\n"
            "接口层建议按职责拆分路由：集合管理、记录管理、检索、RAG 问答与系统信息分别放在不同的 Router 中；"
            "请求体与响应体用 Pydantic 模型声明，让参数校验与接口文档自动完成。"
            "对于会阻塞的 Milvus 调用和同步 HTTP 请求，可以使用普通的 def 路由函数，让 FastAPI 自动放到线程池执行，避免阻塞事件循环。\n\n"
            "统一的异常处理与日志同样重要。把 pymilvus 的 MilvusException 和 gRPC 错误转换成一致的 JSON 错误结构与合适的 HTTP 状态码，"
            "并用中间件为每个请求生成 request_id、记录耗时，可以显著降低排查问题的成本。"
        ),
    },
    {
        "doc_id": "rag-pipeline",
        "source": "RAG_核心流程.md",
        "category": "rag",
        "tags": ["rag", "chunk", "embedding", "prompt"],
        "meta": {"level": "进阶", "order": 5},
        "content": (
            "RAG（Retrieval-Augmented Generation，检索增强生成）通过检索外部知识来增强大语言模型的回答能力。"
            "典型 RAG 流程包括离线入库与在线问答两个阶段。离线入库阶段：加载文档、清洗、文本切分（chunking）、"
            "向量化（embedding）、写入向量数据库并建立索引。\n\n"
            "在线问答阶段：用户提问，问题向量化，在 Milvus 中检索最相关的若干切片，"
            "组装上下文与提示词（prompt），调用 LLM 生成答案，返回答案并附带引用来源。"
            "文本切分常用固定窗口或按段落、句子边界切分，并保留一定重叠（overlap），以避免答案被切断；"
            "块大小需要平衡语义完整性与检索精度。\n\n"
            "RAG 的效果取决于召回与生成两个环节。常见的优化手段包括：混合检索（稠密加 BM25）、"
            "元数据过滤（按分类、来源、租户缩小范围）、重排序（rerank）、上下文压缩、引用标注，"
            "以及构建包含问题与标准答案的评估集，持续衡量召回率与答案准确率。"
        ),
    },
    {
        "doc_id": "uv-python-project",
        "source": "uv_与Python项目管理.md",
        "category": "python",
        "tags": ["uv", "python", "pyproject"],
        "meta": {"level": "入门", "order": 6},
        "content": (
            "uv 是用 Rust 编写的 Python 包与项目管理工具，速度远快于传统的 pip 与 virtualenv。"
            "使用 uv 可以先通过 uv python pin 3.12 固定 Python 版本，再在 pyproject.toml 中声明项目依赖与 requires-python，"
            "然后执行 uv sync 创建虚拟环境并安装锁文件中的全部依赖。\n\n"
            "uv 的常用命令包括：uv init 初始化项目，uv add 添加依赖，uv remove 移除依赖，uv sync 同步环境，"
            "uv run 在项目虚拟环境中执行命令，uv lock 更新锁文件。"
            "uv.lock 应提交到版本库，以保证团队成员与 CI 使用完全一致的依赖版本。\n\n"
            "本项目使用 uv 管理依赖，结合 FastAPI、loguru 与 pymilvus 构建 Milvus 学习和 RAG 演示服务。"
            "启动服务可以使用 uv run uvicorn app.main:app --reload，运行演示数据脚本可以使用 uv run python -m scripts.seed_demo。"
        ),
    },
    {
        "doc_id": "loguru-observability",
        "source": "loguru_日志实践.md",
        "category": "python",
        "tags": ["loguru", "日志", "可观测性"],
        "meta": {"level": "入门", "order": 7},
        "content": (
            "loguru 是 Python 中简洁而强大的日志库。与标准库 logging 相比，"
            "loguru 无需复杂的 Handler、Formatter 配置，只需一行 logger.add 即可把日志同时输出到控制台与文件，"
            "并支持按大小轮转、按天保留和自动压缩。\n\n"
            "在 Web 服务中，可以为每个请求生成唯一 request_id，并通过 logger.contextualize(request_id=...) 绑定到上下文，"
            "让同一请求链路上所有模块输出的日志自动携带同一个 request_id。"
            "再配合中间件记录请求方法、路径、状态码与耗时，就能快速串联一次请求的完整执行过程。\n\n"
            "对于第三方库（如 uvicorn、pymilvus）使用标准库 logging 输出的日志，"
            "可以编写 InterceptHandler 把日志记录转发给 loguru，统一日志格式与落盘策略，避免出现多套日志格式并存的情况。"
        ),
    },
]


def seed_sample_documents(rag_service: RagService) -> SeedResponse:
    """把内置示例文档逐篇入库；已存在的同 doc_id 文档会被覆盖，因此可重复执行。"""
    results = []
    for document in SAMPLE_DOCUMENTS:
        payload = IngestDocumentRequest(**document)
        results.append(rag_service.ingest_document(payload))
    return SeedResponse(
        seeded_documents=len(results),
        total_chunks=sum(item.chunk_count for item in results),
        documents=results,
    )
