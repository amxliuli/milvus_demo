"""
文件说明：学习路线图、过滤表达式示例、curl 示例与练习题（通过 /api/v1/learning/* 接口返回）。
时间：2026-12-31
作者：amx
版本：0.1.0

把这些内容放在代码里并通过 API + Swagger 展示，方便边调接口边对照知识点。
"""

from __future__ import annotations

LEARNING_ROADMAP: list[dict[str, object]] = [
    {
        "id": 1,
        "title": "运行模式与连接",
        "goal": "理解 Milvus Lite 与 Standalone 的区别，知道 MilvusClient 如何连接与查看能力。",
        "knowledge_points": [
            "Milvus Lite：嵌入式本地文件（如 ./data/milvus_demo.db），无需 Docker，适合学习与原型；不支持分区、别名等集群能力。",
            "Milvus Standalone：通过 docker-compose.yml 启动 etcd + MinIO + Milvus，URI 为 http://localhost:19530，能力完整。",
            "pymilvus 的高层客户端 MilvusClient 封装了 Collection / Partition / Index 管理，入门优先掌握它。",
            "应用启动时通过 lifespan 初始化客户端，关闭时释放，避免每个请求重复建连。",
        ],
        "key_apis": ["MilvusClient(uri=...)", "client.list_collections()", "utility.get_server_version()"],
        "endpoints": [
            {"method": "GET", "path": "/api/v1/health", "purpose": "查看连通性与默认集合状态"},
            {"method": "GET", "path": "/api/v1/milvus/info", "purpose": "查看运行模式、版本与能力矩阵"},
        ],
        "practice": "分别以本地文件和 Standalone 作为 MILVUS_URI 启动，比较 /api/v1/milvus/info 的 capabilities 字段。",
    },
    {
        "id": 2,
        "title": "Collection 与 Schema",
        "goal": "掌握字段类型、主键、动态字段、数组/JSON 标量字段与 BM25 Function。",
        "knowledge_points": [
            "Collection 类似表，Schema 由若干 FieldSchema 组成；必须有主键字段，向量字段用于检索。",
            "主键策略：INT64 auto_id=True 由 Milvus 生成自增 ID；VARCHAR 业务主键可让 upsert 幂等（本 Demo 使用 doc_id:chunk_index）。",
            "标量字段：VARCHAR、INT64、BOOL、FLOAT/DOUBLE、ARRAY、JSON；JSON 与 ARRAY 可用于灵活过滤。",
            "enable_dynamic_field=True 允许写入 Schema 之外的字段（本 Demo 通过 extra 传入），保存在隐藏的 $meta 中。",
            "BM25 Function：对开启 enable_analyzer 的 text 字段自动分词并生成 sparse 稀疏向量，插入时无需手写 sparse。",
            "Milvus Lite 的 describe_collection 可能不回显 functions 列表，但 BM25 实际生效；本 Demo 用 bm25_enabled 字段与 keyword 检索验证。",
            "向量维度在集合创建后不可修改；切换 Embedding 模型后必须重建集合。",
        ],
        "key_apis": ["FieldSchema", "CollectionSchema", "Function(FunctionType.BM25)", "client.create_collection", "client.describe_collection"],
        "endpoints": [
            {"method": "GET", "path": "/api/v1/collections", "purpose": "列出集合"},
            {"method": "POST", "path": "/api/v1/collections", "purpose": "创建集合（Schema -> 索引 -> load）"},
            {"method": "GET", "path": "/api/v1/collections/{collection_name}", "purpose": "查看字段、索引、统计、加载状态"},
            {"method": "DELETE", "path": "/api/v1/collections/{collection_name}", "purpose": "删除集合"},
        ],
        "practice": "调用 describe 接口，找到 dense 的 dim、text 的 analyzer_params、functions 与 load_state 字段。",
    },
    {
        "id": 3,
        "title": "索引、加载与搜索参数",
        "goal": "理解索引类型、度量类型、load/release 生命周期，以及 ef / nprobe 对召回与延迟的影响。",
        "knowledge_points": [
            "向量字段必须建索引才能 ANN 检索；建索引后还要 load_collection 才能被搜索。",
            "AUTOINDEX 自动选型（Lite 内部近似 HNSW）；FLAT 暴力精确检索；IVF_FLAT 通过 nlist 聚类、nprobe 控制扫描桶数；HNSW 由 M/efConstruction 建图、ef 控制搜索宽度。",
            "度量类型：COSINE（越大越相似）、IP（越大越相似）、L2（越小越相似）；建索引与检索必须一致。",
            "Milvus 一个字段只支持一个索引，想替换索引需要先 release、drop_index 再重新创建并 load。",
            "Milvus Lite 仅支持 AUTOINDEX / FLAT / IVF_FLAT；HNSW、IVF_SQ8 等需 Standalone。",
            "release_collection 会从查询节点内存卸载数据，数据不会丢失；Standalone 下 released 状态检索会报错，需要重新 load。Milvus Lite 会自动按需加载，因此观察不到失败。",
        ],
        "key_apis": ["client.prepare_index_params()", "client.create_index", "client.drop_index", "client.load_collection", "client.release_collection"],
        "endpoints": [
            {"method": "GET", "path": "/api/v1/collections/{collection_name}/indexes", "purpose": "列出索引详情"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/indexes", "purpose": "替换性创建自定义索引（需先删旧索引）"},
            {"method": "DELETE", "path": "/api/v1/collections/{collection_name}/indexes/{index_name}", "purpose": "删除索引"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/load", "purpose": "加载集合"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/release", "purpose": "释放集合"},
        ],
        "practice": "在 Standalone 下删除 dense_idx，改用 HNSW（metric COSINE）重建并 load，再用不同 ef 值对比检索结果。",
    },
    {
        "id": 4,
        "title": "写入、更新与删除",
        "goal": "掌握 insert / upsert / delete 的语义差异与主键设计。",
        "knowledge_points": [
            "insert 是追加语义，不保证幂等（重复主键的行为随版本/部署形态可能不同，可能保留重复实体或覆盖）；upsert 按主键覆盖或新增，整行替换（未传字段按默认值处理）。",
            "本 Demo 用 doc_id:chunk_index 作为业务主键，RAG 入库采用“按 doc_id 删除旧切片 + 插入新切片”，避免残留脏数据。",
            "delete 支持按主键列表或过滤表达式；Milvus 删除是标记删除，后台 compaction 才真正清理。",
            "consistency_level=Strong 保证读己之写，演示最直观；Session/Bounded/Eventually 延迟更低但可能读到旧数据。Milvus Lite 会接受该参数但可能始终按 Strong 处理，Standalone 下更容易观察差异。",
            "flush 将增量数据落成 sealed segment；高频 flush 会产生大量小文件，不建议在每次写入后调用。",
            "compact 会合并 segment 并清理已删除数据，Lite 可能不支持，Standalone 可用。",
        ],
        "key_apis": ["client.insert", "client.upsert", "client.delete", "client.flush", "client.compact"],
        "endpoints": [
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/records", "purpose": "insert 单条记录"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/records/batch", "purpose": "insert 批量记录"},
            {"method": "PUT", "path": "/api/v1/collections/{collection_name}/records", "purpose": "upsert 单条记录"},
            {"method": "DELETE", "path": "/api/v1/collections/{collection_name}/records/{record_id}", "purpose": "按主键删除"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/records/delete", "purpose": "按 ids 或 filter 删除"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/flush", "purpose": "手动 flush"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/compact", "purpose": "手动压缩（Lite 受限）"},
        ],
        "practice": "插入一条记录并记录 id；用 PUT /records 修改同一 id 的 text 后重新查询；再按 doc_id 过滤删除。",
    },
    {
        "id": 5,
        "title": "标量查询与过滤表达式",
        "goal": "熟练使用 query / get / count 与过滤语法，为向量检索的预过滤打基础。",
        "knowledge_points": [
            "query 用于标量查询；filter 为空时 Milvus 要求必须提供 limit，否则报错。",
            "get 是便捷方法，底层等价于按主键的 query；count(*) 可统计满足条件的行数。",
            "过滤语法支持比较运算、in、not in、like、逻辑组合 and/or、ARRAY_CONTAINS、JSON 下标 meta[\"key\"]。",
            "过滤字符串中的值需要用双引号包裹并转义；Demo 的 escape_filter_string 展示了安全拼接方式。",
            "query_iterator 适合超过单次 query 上限的全量导出；Lite 兼容性不足时 Demo 会自动降级为 query(limit=16384)。",
        ],
        "key_apis": ["client.query", "client.get", "output_fields=[\"count(*)\"]", "client.query_iterator"],
        "endpoints": [
            {"method": "GET", "path": "/api/v1/collections/{collection_name}/records/{record_id}", "purpose": "按主键获取单条"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/records/query", "purpose": "条件查询"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/records/count", "purpose": "条件计数"},
            {"method": "GET", "path": "/api/v1/learning/filters", "purpose": "查看过滤表达式示例"},
        ],
        "practice": "用 ARRAY_CONTAINS(tags, \"rag\") 与 meta[\"order\"] >= 2 组合过滤，观察 count 与 query 的结果是否一致。",
    },
    {
        "id": 6,
        "title": "向量检索进阶",
        "goal": "掌握语义检索、预过滤、输出字段、分页与范围检索。",
        "knowledge_points": [
            "检索链路：问题 -> embedding -> 在 dense 索引中找最近邻 -> 按相似度返回 top_k。",
            "filter 是预过滤：Milvus 先按标量条件筛选，再在子集内做向量检索，可用于租户隔离与分类检索。",
            "output_fields 控制返回字段，避免把大字段或向量返回给调用方；不指定时只返回标量字段。",
            "offset 可实现浅分页，但深分页会扫描更多候选，生产通常用游标或 search_iterator。",
            "范围检索：同时传 radius 与 range_filter。COSINE/IP 取 radius < score <= range_filter；L2 取 range_filter <= distance < radius。",
            "hash 向量只做词面匹配；换成真实 Embedding 后，语义相近但用词不同的问法也能召回。",
        ],
        "key_apis": ["client.search(anns_field=\"dense\", ...)", "search_params", "filter", "offset", "radius / range_filter"],
        "endpoints": [
            {"method": "POST", "path": "/api/v1/search/vector", "purpose": "稠密向量检索（支持 filter / offset / radius / ef / nprobe）"},
        ],
        "practice": "对同一问题分别加 filter=\"category == \\\"milvus\\\"\" 与不加过滤，比较 top_k 结果；再尝试 radius=0.5, range_filter=1.0 的范围检索。",
    },
    {
        "id": 7,
        "title": "BM25 全文检索与混合检索",
        "goal": "理解稀疏向量、BM25、RRF 与加权融合，掌握 hybrid_search 的用法。",
        "knowledge_points": [
            "BM25 基于词频与逆文档频率打分，擅长专有名词、术语、代码标识符的精确匹配。",
            "稀疏向量只存非零维度；Milvus 2.5+ 的 BM25 Function 在写入时自动由 text 生成 sparse，无需手工计算。",
            "全文检索：data 直接传查询字符串，anns_field=\"sparse\"，metric_type=BM25。",
            "混合检索：构造多个 AnnSearchRequest（dense + sparse），再用 RRFRanker(k) 或 WeightedRanker(w1, w2) 融合。",
            "RRF 只看排名，分数形如 1/(k+rank)，典型值 0.016~0.03，设置 min_score 时要注意量纲。",
            "WeightedRanker 会先归一化各路分数再加权，权重需在 (0,1) 且和为 1。",
        ],
        "key_apis": ["client.search(anns_field=\"sparse\")", "AnnSearchRequest", "client.hybrid_search", "RRFRanker", "WeightedRanker"],
        "endpoints": [
            {"method": "POST", "path": "/api/v1/search/keyword", "purpose": "BM25 全文检索"},
            {"method": "POST", "path": "/api/v1/search/hybrid", "purpose": "混合检索（rrf / weighted）"},
        ],
        "practice": "搜索 “hybrid_search RRF 权重” 这类包含关键词的问题，分别比较 dense、bm25、hybrid 三种模式的结果与 score_type。",
    },
    {
        "id": 8,
        "title": "分区与别名（Standalone 专属）",
        "goal": "了解多租户/按时间分区查询，以及利用别名做蓝绿切换；理解 Lite 的能力边界。",
        "knowledge_points": [
            "分区是集合内的物理/逻辑划分，检索时通过 partition_names 限定扫描范围；写入时通过 partition_name 指定分区。",
            "分区键（partition key）可在普通 Schema 中按字段自动路由，适合多租户；本 Demo 演示的是手动分区的基础 API。",
            "别名是指向集合的指针，业务读写别名；新版本集合验证通过后，用 alter_alias 原子切换，无需改业务代码。",
            "Milvus Lite 不支持分区与别名，本 Demo 会返回 HTTP 501 并附带切换 Standalone 的提示。",
        ],
        "key_apis": ["client.create_partition", "client.list_partitions", "client.load_partitions", "client.create_alias", "client.alter_alias"],
        "endpoints": [
            {"method": "GET", "path": "/api/v1/collections/{collection_name}/partitions", "purpose": "列出分区"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/partitions", "purpose": "创建分区"},
            {"method": "DELETE", "path": "/api/v1/collections/{collection_name}/partitions/{partition_name}", "purpose": "删除分区"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/partitions/load", "purpose": "加载分区"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/partitions/release", "purpose": "释放分区"},
            {"method": "GET", "path": "/api/v1/collections/{collection_name}/aliases", "purpose": "列出别名"},
            {"method": "POST", "path": "/api/v1/collections/{collection_name}/aliases", "purpose": "创建别名"},
            {"method": "PUT", "path": "/api/v1/collections/{collection_name}/aliases/{alias}", "purpose": "修改别名指向"},
            {"method": "DELETE", "path": "/api/v1/collections/{collection_name}/aliases/{alias}", "purpose": "删除别名"},
        ],
        "practice": "切换到 Standalone 后，为 knowledge_chunks 创建 tenant_a 分区与 knowledge_live 别名，并观察 list 结果；再切回 Lite 观察 501 错误结构。",
    },
    {
        "id": 9,
        "title": "RAG 实战：从文档到带引用的回答",
        "goal": "跑通完整 RAG 链路，理解切分、向量化、召回、Prompt 与生成各环节的职责。",
        "knowledge_points": [
            "入库：source + content 生成 doc_id -> 切分 chunk -> embedding -> 删除旧切片 -> 批量写入 Milvus。",
            "切分：按段落/句子边界贪心合并，块大小 500 字、重叠 80 字是 Demo 默认值，可按文档类型调整。",
            "检索：默认 hybrid（RRF 融合 dense + BM25），支持 category/source 预过滤与 min_score 阈值。",
            "上下文构建：限制总字符数（RAG_MAX_CONTEXT_CHARS），给每条资料编号，Prompt 要求模型只依据资料回答并标注 [n]。",
            "生成：OpenAI 兼容 /chat/completions；未配置 LLM_API_KEY 或调用失败时降级为 retrieval_only 检索摘要，流程仍可演练。",
            "返回 prompt 字段便于观察实际发送给模型的内容；RAG 评估可从“召回是否包含答案切片”和“回答是否正确引用”两方面入手。",
        ],
        "key_apis": ["split_text", "EmbeddingProvider.embed_documents", "MilvusService.insert_records", "RagService.ask"],
        "endpoints": [
            {"method": "POST", "path": "/api/v1/rag/documents", "purpose": "JSON 入库一篇文档"},
            {"method": "POST", "path": "/api/v1/rag/documents/upload", "purpose": "上传 .txt / .md 文件入库"},
            {"method": "POST", "path": "/api/v1/rag/documents/seed", "purpose": "导入 7 篇内置示例文档"},
            {"method": "GET", "path": "/api/v1/rag/documents", "purpose": "聚合查看文档列表"},
            {"method": "GET", "path": "/api/v1/rag/documents/{doc_id}", "purpose": "查看文档切片"},
            {"method": "DELETE", "path": "/api/v1/rag/documents/{doc_id}", "purpose": "删除文档及切片"},
            {"method": "POST", "path": "/api/v1/rag/ask", "purpose": "检索增强问答"},
        ],
        "practice": "先调用 /documents/seed，再向 /rag/ask 提问 “Milvus 的混合检索用什么融合排序器？”，检查 contexts 与 prompt，并配置真实 LLM 对比 answer_source。",
    },
    {
        "id": 10,
        "title": "生产化与进阶方向",
        "goal": "知道从 Demo 走向生产还需要补齐哪些能力。",
        "knowledge_points": [
            "真实 Embedding：切换 openai_compatible，确认输出维度与索引维度一致，重建集合后再入库。",
            "召回优化：混合检索 + rerank 模型（如 Cross-Encoder）、查询改写、相邻块扩展、上下文去重与压缩。",
            "多租户：Standalone 使用 partition key 或分区隔离，并在所有查询上强制带租户过滤，避免越权召回。",
            "可靠性与运维：Milvus 集群模式、副本与资源组、监控（Prometheus / Grafana）、备份恢复、限流与超时。",
            "安全：过滤表达式参数化/转义、上传文件类型与大小校验、Prompt 注入防护、LLM 输出审计。",
            "评估：建立问答评测集，度量 Recall@K、MRR、答案准确率与引用正确率，持续回归。",
        ],
        "key_apis": ["embedding provider", "rerank", "partition key", "search_iterator", "Milvus 监控与备份工具"],
        "endpoints": [
            {"method": "GET", "path": "/api/v1/health", "purpose": "健康检查"},
            {"method": "POST", "path": "/api/v1/rag/ask", "purpose": "对比 dense / bm25 / hybrid 三种检索模式"},
        ],
        "practice": "修改 EMBEDDING_PROVIDER 与 EMBEDDING_DIM 接入真实模型，删除旧集合后重新 seed，并记录同一批问题的检索结果差异。",
    },
]

FILTER_EXAMPLES: list[dict[str, str]] = [
    {"category": "字符串相等", "expression": 'category == "milvus"', "note": "最常用的分类过滤"},
    {"category": "字符串不等", "expression": 'source != "inline"', "note": "排除手工录入的数据"},
    {"category": "IN 列表", "expression": 'category in ["milvus", "rag"]', "note": "多分类召回"},
    {"category": "数值比较", "expression": "chunk_index == 0", "note": "只取每篇文档的第一个切片"},
    {"category": "时间范围", "expression": "created_at >= 1700000000", "note": "按写入时间过滤"},
    {"category": "LIKE 前缀", "expression": 'doc_id like "milvus%"', "note": "VARCHAR 模式匹配"},
    {"category": "数组包含", "expression": 'ARRAY_CONTAINS(tags, "rag")', "note": "tags 是 ARRAY<VARCHAR> 字段"},
    {"category": "JSON 下标", "expression": 'meta["level"] == "进阶"', "note": "访问 JSON 字段中的键"},
    {"category": "JSON 数值", "expression": 'meta["order"] >= 2', "note": "JSON 中的数字比较"},
    {"category": "逻辑组合", "expression": 'category == "milvus" and chunk_index == 0', "note": "and / or 可自由组合，or 建议加括号"},
    {"category": "主键过滤", "expression": 'id in ["milvus-intro:0", "milvus-intro:1"]', "note": "按业务主键批量取"},
    {"category": "动态字段", "expression": 'tenant == "team_a"', "note": "需先通过 extra 写入动态字段 tenant"},
]

CURL_EXAMPLES: list[dict[str, str]] = [
    {
        "title": "1. 查看运行模式与能力",
        "command": "curl -s http://127.0.0.1:8000/api/v1/milvus/info | python3 -m json.tool",
    },
    {
        "title": "2. 导入 7 篇示例文档",
        "command": "curl -s -X POST http://127.0.0.1:8000/api/v1/rag/documents/seed | python3 -m json.tool",
    },
    {
        "title": "3. 查看集合结构与索引",
        "command": "curl -s http://127.0.0.1:8000/api/v1/collections/knowledge_chunks | python3 -m json.tool",
    },
    {
        "title": "4. 稠密向量检索（带分类预过滤）",
        "command": (
            "curl -s -X POST http://127.0.0.1:8000/api/v1/search/vector \\\n"
            "  -H 'Content-Type: application/json' \\\n"
            "  -d '{\"query\":\"Milvus 索引与度量\",\"top_k\":3,\"filter\":\"category == \\\"milvus\\\"\"}' \\\n"
            "  | python3 -m json.tool"
        ),
    },
    {
        "title": "5. BM25 全文检索",
        "command": (
            "curl -s -X POST http://127.0.0.1:8000/api/v1/search/keyword \\\n"
            "  -H 'Content-Type: application/json' \\\n"
            "  -d '{\"query\":\"hybrid_search RRF\",\"top_k\":3}' | python3 -m json.tool"
        ),
    },
    {
        "title": "6. 混合检索（RRF 融合）",
        "command": (
            "curl -s -X POST http://127.0.0.1:8000/api/v1/search/hybrid \\\n"
            "  -H 'Content-Type: application/json' \\\n"
            "  -d '{\"query\":\"Milvus 混合检索 RRF 与 WeightedRanker\",\"top_k\":3,\"ranker\":\"rrf\"}' \\\n"
            "  | python3 -m json.tool"
        ),
    },
    {
        "title": "7. RAG 问答（未配置 LLM 自动降级为检索摘要）",
        "command": (
            "curl -s -X POST http://127.0.0.1:8000/api/v1/rag/ask \\\n"
            "  -H 'Content-Type: application/json' \\\n"
            "  -d '{\"question\":\"Milvus 的混合检索用什么融合排序器？\",\"top_k\":3,\"mode\":\"hybrid\"}' \\\n"
            "  | python3 -m json.tool"
        ),
    },
    {
        "title": "8. 标量查询：JSON 与数组过滤",
        "command": (
            "curl -s -X POST http://127.0.0.1:8000/api/v1/collections/knowledge_chunks/records/query \\\n"
            "  -H 'Content-Type: application/json' \\\n"
            "  -d '{\"filter\":\"category == \\\"milvus\\\" and meta[\\\"order\\\"] >= 2\",\"limit\":10}' \\\n"
            "  | python3 -m json.tool"
        ),
    },
]

EXERCISES: list[dict[str, str]] = [
    {
        "title": "练习 1：观察索引生命周期",
        "task": "调用 release 接口后查看 load_state 并立即向量检索；再 load 后重试。Standalone 下对比“未加载报错”，Lite 下观察自动按需加载。",
        "hint": "理解“数据在存储中”和“集合已加载到查询内存”是两件事；需要观察 released 报错时请启动 Standalone。",
    },
    {
        "title": "练习 2：替换索引类型",
        "task": "在 Standalone 下删除 dense_idx，创建 IVF_FLAT（metric_type=L2）并 load，再分别用 nprobe=1 和 nprobe=16 检索对比。",
        "hint": "切换 metric_type 后分数语义会从“越大越好”变成“越小越好”；注意搜索参数只对对应索引生效。",
    },
    {
        "title": "练习 3：过滤器与阈值",
        "task": "对问题 “RAG 的流程是什么？” 分别使用 category=rag、category=milvus 和不加过滤调用 /rag/ask。",
        "hint": "观察 contexts 数量变化，理解预过滤如何缩小候选集。",
    },
    {
        "title": "练习 4：主键与 Upsert",
        "task": "向集合插入一条 id=manual-test:0 的记录，再用 PUT /records 修改同 id 的 text，对比 query 结果。",
        "hint": "upsert 是整行覆盖，meta、tags 等未传字段会被默认值覆盖。",
    },
    {
        "title": "练习 5：动态字段",
        "task": "插入记录时通过 extra 写入 {\"tenant\": \"team_a\"}，再分别用 query 与 vector search 的 filter=\"tenant == \\\"team_a\\\"\" 过滤。",
        "hint": "动态字段存在于 $meta 中，但在过滤表达式里可直接使用字段名。",
    },
    {
        "title": "练习 6：混合检索权重",
        "task": "同一个问题分别用 ranker=rrf、ranker=weighted 且 dense_weight=0.2/0.8 检索，比较排序差异。",
        "hint": "用包含专有名词（如 hybrid_search、WeightedRanker）的问题更容易看出 BM25 的作用。",
    },
    {
        "title": "练习 7：切换真实 Embedding",
        "task": "配置 openai_compatible（或本地 Ollama）与正确的 EMBEDDING_DIM，删除旧集合并重建，然后重新 seed 与提问。",
        "hint": "维度不一致时 Milvus 会报错；最稳妥的方式是 drop_collection 后重新创建。",
    },
    {
        "title": "练习 8：Standalone 专属能力",
        "task": "执行 docker compose up -d，将 MILVUS_URI 改为 http://localhost:19530，体验分区、别名，并对比 Lite 下的 501 响应。",
        "hint": "Standalone 下可尝试 HNSW、IVF_SQ8、compact，以及更大的数据集。",
    },
]
