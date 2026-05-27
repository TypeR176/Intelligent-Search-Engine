# 智搜引擎 - 企业级多源智能检索系统

基于 **LangGraph 状态图 + 多路召回 + 融合排序 + 重排序** 构建的企业级 RAG 系统，专注于异构数据源的智能融合检索，为企业提供精准、高效、可追溯的知识问答服务。

## 系统架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          客户端层                                        │
│                                                                         │
│  ┌────────────────────────────┐  ┌────────────────────────────────────┐ │
│  │  chat.html (查询前端)      │  │  import.html (知识库管理前端)       │ │
│  │  SSE 流式对话 / 历史管理    │  │  文件上传 / 任务进度轮询            │ │
│  └─────────────┬──────────────┘  └──────────────┬─────────────────────┘ │
│                │ HTTP POST                       │ HTTP POST             │
└────────────────┼─────────────────────────────────┼──────────────────────┘
                 │                                 │
                 ▼                                 ▼
┌────────────────────────────────┐  ┌─────────────────────────────────────┐
│   查询服务 (query_service.py)  │  │   导入服务 (file_import_service.py) │
│   FastAPI :8001                │  │   FastAPI :8000                     │
│                                │  │                                     │
│   POST /query   查询接口       │  │   POST /upload  文件上传            │
│   GET  /stream  SSE流式推送    │  │   GET  /status  任务进度查询        │
│   GET  /history 历史记录       │  │   GET  /import.html 管理页面        │
│   DELETE /history 清除历史     │  │                                     │
└───────────────┬────────────────┘  └───────────────┬─────────────────────┘
                │                                   │
                ▼                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     LangGraph 状态图工作流引擎                           │
│                                                                         │
│  ╔═══════════════════════════════════════════════════════════════════╗  │
│  ║                    查询流程 (Query Graph)                         ║  │
│  ║                                                                   ║  │
│  ║  ┌─────────────────┐                                             ║  │
│  ║  │ 商品名确认节点    │                                             ║  │
│  ║  │ (item_name_      │──── 有答案? ──→ 直接输出 ──→ END           ║  │
│  ║  │  confirm)        │                                             ║  │
│  ║  └────────┬─────────┘                                             ║  │
│  ║           │ 无答案                                                ║  │
│  ║           ▼                                                       ║  │
│  ║  ┌─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─┐ ║  │
│  ║    并发四路搜索 (node_multi_search)                               ║  │
│  ║  └ ─ ─ ┬ ─ ─ ─ ─ ─ ┬ ─ ─ ─ ─ ─ ┬ ─ ─ ─ ─ ─ ┬ ─ ─ ─ ─ ─ ─ ─ ┘ ║  │
│  ║        │            │            │            │                   ║  │
│  ║        ▼            ▼            ▼            ▼                   ║  │
│  ║  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐            ║  │
│  ║  │ 向量检索  │ │ HyDE检索 │ │ MCP联网  │ │ 知识图谱 │            ║  │
│  ║  │Embedding │ │ 假设文档 │ │ WebSearch│ │  Neo4j   │            ║  │
│  ║  │ BGE-M3   │ │ +Embedding│ │ (SSE)   │ │          │            ║  │
│  ║  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘            ║  │
│  ║       │            │            │            │                   ║  │
│  ║  └ ─ ─ ─ ─ ─ ─ ─ ─ ┼ ─ ─ ─ ─ ─ ┼ ─ ─ ─ ─ ─ ┼ ─ ─ ─ ─ ─ ─ ─ ─ ┘ ║  │
│  ║                      ▼                                               ║  │
│  ║              ┌───────────────┐                                       ║  │
│  ║              │  RRF 融合排序  │  ← 倒数排名融合 (Reciprocal Rank     ║  │
│  ║              │  (node_rrf)   │     Fusion, k=60)                    ║  │
│  ║              └───────┬───────┘                                       ║  │
│  ║                      ▼                                               ║  │
│  ║              ┌───────────────┐                                       ║  │
│  ║              │ Rerank 重排序  │  ← BGE-Reranker + 动态TopK          ║  │
│  ║              │ (node_rerank) │     (断崖阈值截断)                    ║  │
│  ║              └───────┬───────┘                                       ║  │
│  ║                      ▼                                               ║  │
│  ║              ┌───────────────┐                                       ║  │
│  ║              │ 答案生成节点   │  ← Prompt组装 + LLM生成              ║  │
│  ║              │(answer_output)│     + 图片提取 + 历史写入             ║  │
│  ║              └───────┬───────┘                                       ║  │
│  ║                      ▼                                               ║  │
│  ║                     END                                              ║  │
│  ╚══════════════════════════════════════════════════════════════════════╝  │
│                                                                         │
│  ╔═══════════════════════════════════════════════════════════════════╗  │
│  ║                    导入流程 (Import Graph)                        ║  │
│  ║                                                                   ║  │
│  ║  ┌──────────┐   ┌──────────────┐   ┌──────────────┐              ║  │
│  ║  │ 入口节点  │──→│ PDF转MD      │──→│ MD图片处理    │              ║  │
│  ║  │ (entry)  │   │ (pdf_to_md)  │   │ (md_img)     │              ║  │
│  ║  └──────────┘   └──────────────┘   └──────┬───────┘              ║  │
│  ║       │ (MD直接) ─────────────────────────┘                      ║  │
│  ║       │ (无配置) → END                                            ║  │
│  ║                                           ▼                       ║  │
│  ║  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐          ║  │
│  ║  │ 文档分块      │←──│              │   │              │          ║  │
│  ║  │(doc_split)   │   │ 项目名识别    │←──│ BGE向量化    │          ║  │
│  ║  └──────┬───────┘   │(item_name_   │   │(bge_embed)  │          ║  │
│  ║         │           │ recognition) │   └──────────────┘          ║  │
│  ║         ▼           └──────────────┘                             ║  │
│  ║  ┌──────────────┐         │                                      ║  │
│  ║  │ Milvus入库   │←────────┘                                      ║  │
│  ║  │(import_milvus)│──→ END                                        ║  │
│  ║  └──────────────┘                                                ║  │
│  ╚═══════════════════════════════════════════════════════════════════╝  │
└─────────────────────────────────────────────────────────────────────────┘
                 │                                   │
                 ▼                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           数据与模型层                                    │
│                                                                         │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────────┐ │
│  │  Milvus         │  │  MongoDB        │  │  Neo4j                  │ │
│  │  向量数据库      │  │  会话历史存储    │  │  知识图谱               │ │
│  │                 │  │                 │  │                         │ │
│  │  kb_chunks      │  │  聊天记录       │  │  实体关系查询            │ │
│  │  (稠密+稀疏     │  │  会话管理       │  │                         │ │
│  │   混合索引)     │  │                 │  │                         │ │
│  └─────────────────┘  └─────────────────┘  └─────────────────────────┘ │
│                                                                         │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────────┐ │
│  │  MinIO          │  │  DashScope      │  │  本地模型               │ │
│  │  对象存储        │  │  通义千问 API    │  │                         │ │
│  │                 │  │                 │  │  BGE-M3 (嵌入)          │ │
│  │  PDF/文件       │  │  qwen-flash     │  │  BGE-Reranker (重排)    │ │
│  │  持久化         │  │  qwen3-vl-flash │  │                         │ │
│  └─────────────────┘  └─────────────────┘  └─────────────────────────┘ │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  MCP (百炼 WebSearch)  ← SSE 协议异步调用，联网搜索非阻塞执行    │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

## 三级检索排序策略

```
┌─────────────────────────────────────────────────────────────────┐
│                     第一级：多路召回                              │
│                                                                 │
│   用户问题 ──→ 商品名确认 + 问题改写                              │
│                    │                                            │
│       ┌────────────┼────────────┬──────────────┐                │
│       ▼            ▼            ▼              ▼                │
│  ┌─────────┐ ┌─────────┐ ┌──────────┐ ┌───────────┐           │
│  │稠密+稀疏│ │HyDE假设 │ │MCP联网   │ │Neo4j图谱  │           │
│  │混合向量 │ │文档向量 │ │WebSearch │ │实体关系   │           │
│  │BGE-M3   │ │LLM+BGE │ │SSE异步   │ │Cypher    │           │
│  └────┬────┘ └────┬────┘ └────┬─────┘ └─────┬─────┘           │
│       │           │           │              │                 │
└───────┼───────────┼───────────┼──────────────┼─────────────────┘
        │           │           │              │
        ▼           ▼           ▼              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     第二级：RRF 融合排序                          │
│                                                                 │
│   公式: score += weight × 1/(k + rank),  k=60                   │
│                                                                 │
│   Embedding源 (weight=1.0) + HyDE源 (weight=1.0)               │
│                          │                                      │
│                          ▼                                      │
│              融合去重 + 排名加权 → Top-K                         │
└──────────────────────────────────┬──────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│                     第三级：BGE-Reranker 重排序                   │
│                                                                 │
│   本地知识库文档 + MCP联网文档 → 标准化合并                        │
│                          │                                      │
│                          ▼                                      │
│              BGE-Reranker 计算相关性得分                          │
│                          │                                      │
│                          ▼                                      │
│              动态 TopK 截断 (断崖阈值检测)                        │
│              ├─ 硬上限: max=10                                   │
│              ├─ 硬下限: min=1                                    │
│              ├─ 相对断崖: gap_ratio=0.25                         │
│              └─ 绝对断崖: gap_abs=0.5                            │
│                          │                                      │
│                          ▼                                      │
│                 最终 Top-K 高相关性文档                            │
└─────────────────────────────────────────────────────────────────┘
```

## 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| **工作流引擎** | LangGraph | 有状态图编排，支持条件路由与并行执行 |
| **LLM** | DashScope qwen-flash | 商品名识别、问题改写、HyDE、答案生成 |
| **嵌入模型** | BGE-M3 (本地) | 稠密+稀疏双路向量生成，支持混合检索 |
| **重排序模型** | BGE-Reranker-Large (本地) | 查询-文档对相关性打分 |
| **向量数据库** | Milvus | 稠密+稀疏混合索引，加权搜索 |
| **文档存储** | MongoDB | 会话级历史记录管理 |
| **对象存储** | MinIO | PDF/文件持久化存储 |
| **知识图谱** | Neo4j | 实体关系查询（预留） |
| **联网搜索** | MCP (百炼 WebSearch) | SSE 协议异步调用 |
| **PDF 解析** | Magic-PDF (MinerU) | 智能 PDF 解析转 Markdown |
| **Web 框架** | FastAPI | 异步 REST API + SSE 流式响应 |
| **日志** | Loguru | 结构化日志 + 文件轮转 |

## 项目结构

```
PythonProject16/
├── app/                            # 应用核心代码
│   ├── query_process/              # 查询处理模块
│   │   ├── agent/                  # LangGraph 查询工作流
│   │   │   ├── main_graph.py       #   查询状态图定义 (8节点+条件路由)
│   │   │   ├── state.py            #   查询状态 TypedDict 定义
│   │   │   └── nodes/              #   工作流节点
│   │   │       ├── node_item_name_confirm.py   # 商品名确认 (LLM提取+Milvus匹配)
│   │   │       ├── node_search_embedding.py    # 向量检索 (BGE-M3稠密+稀疏混合)
│   │   │       ├── node_search_embedding_hyde.py # HyDE检索 (假设文档+向量)
│   │   │       ├── node_web_search_mcp.py      # MCP联网搜索 (SSE异步)
│   │   │       ├── node_query_kg.py            # 知识图谱查询 (Neo4j)
│   │   │       ├── node_rrf.py                 # RRF倒数排名融合
│   │   │       ├── node_rerank.py              # BGE-Reranker重排序+动态TopK
│   │   │       └── node_answer_output.py       # 答案生成 (Prompt+LLM+SSE流式)
│   │   ├── api/
│   │   │   └── query_service.py    #   查询 FastAPI 服务 (:8001)
│   │   └── page/
│   │       └── chat.html           #   查询前端页面
│   │
│   ├── import_process/             # 导入处理模块
│   │   ├── agent/                  # LangGraph 导入工作流
│   │   │   ├── main_graph.py       #   导入状态图定义 (7节点+条件路由)
│   │   │   ├── state.py            #   导入状态 TypedDict 定义
│   │   │   └── nodes/              #   工作流节点
│   │   │       ├── node_entry.py               # 入口节点 (参数校验)
│   │   │       ├── node_pdf_to_md.py           # PDF转MD (MinerU解析)
│   │   │       ├── node_md_img.py              # MD图片处理
│   │   │       ├── node_document_split.py      # 文档分块 (RecursiveTextSplitter)
│   │   │       ├── node_item_name_recognition.py # 项目名识别 (LLM)
│   │   │       ├── node_bge_embedding.py       # BGE向量化
│   │   │       └── node_import_milvus.py       # Milvus入库
│   │   ├── api/
│   │   │   └── file_import_service.py  # 导入 FastAPI 服务 (:8000)
│   │   └── page/
│   │       └── import.html         #   导入前端页面
│   │
│   ├── clients/                    # 外部服务客户端
│   │   ├── milvus_utils.py         #   Milvus 向量数据库操作
│   │   ├── mongo_history_utils.py  #   MongoDB 会话历史管理
│   │   ├── neo4j_utils.py          #   Neo4j 知识图谱操作
│   │   └── minio_utils.py          #   MinIO 对象存储操作
│   │
│   ├── lm/                         # 大模型与向量化
│   │   ├── lm_utils.py             #   LLM 客户端 (DashScope qwen-flash)
│   │   ├── embedding_utils.py      #   BGE-M3 嵌入向量生成
│   │   └── reranker_utils.py       #   BGE-Reranker 重排序模型
│   │
│   ├── conf/                       # 配置模块
│   │   ├── lm_config.py            #   LLM 配置
│   │   ├── embedding_config.py     #   嵌入模型配置
│   │   ├── reranker_config.py      #   重排序模型配置
│   │   ├── milvus_config.py        #   Milvus 配置
│   │   ├── mineru_config.py        #   MinerU (PDF解析) 配置
│   │   ├── minio_config.py         #   MinIO 配置
│   │   └── bailian_mcp_config.py   #   百炼 MCP 配置
│   │
│   ├── core/                       # 核心工具
│   │   ├── load_prompt.py          #   Prompt 模板加载器
│   │   └── logger.py               #   Loguru 日志配置
│   │
│   ├── tool/                       # 模型下载工具
│   │   ├── download_bgem3.py       #   BGE-M3 模型下载
│   │   └── download_reranker.py    #   BGE-Reranker 模型下载
│   │
│   └── utils/                      # 工具函数
│       ├── sse_utils.py            #   SSE 流式推送工具
│       ├── task_utils.py           #   任务状态管理
│       ├── format_utils.py         #   格式化工具
│       ├── path_util.py            #   路径工具
│       └── rate_limit_utils.py     #   限流工具
│
├── prompts/                        # Prompt 模板
│   ├── answer_out.prompt           #   答案生成 Prompt
│   ├── hyde_prompt.prompt          #   HyDE 假设文档生成 Prompt
│   ├── rewritten_query_and_itemnames.prompt  # 问题改写+商品名提取 Prompt
│   ├── product_recognition_system.prompt     # 商品识别系统 Prompt
│   ├── item_name_recognition.prompt          # 项目名识别 Prompt
│   └── image_summary.prompt                  # 图片摘要 Prompt
│
├── doc/                            # 知识库源文档 (87个PDF)
├── output/                         # 处理输出目录
├── logs/                           # 日志文件目录
├── .env                            # 环境变量配置
└── pyproject.toml                  # Python 项目配置 (uv)
```

## 快速开始

### 环境要求

- Python 3.11+
- Milvus 向量数据库
- MongoDB
- MinIO 对象存储
- Neo4j 图数据库（可选）

### 1. 安装依赖

```bash
# 使用 uv 安装（推荐）
uv pip install -r pyproject.toml

# 或使用 pip
pip install -r requirements.txt
```

### 2. 配置环境变量

编辑 `.env` 文件：

```env
# LLM 配置
OPENAI_API_KEY=your_dashscope_api_key
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_DEFAULT_MODEL=qwen-flash

# BGE 嵌入模型（本地）
BGE_M3_PATH=/path/to/bge-m3
BGE_DEVICE=cpu  # 或 cuda:0

# Milvus
MILVUS_URL=http://localhost:19530
CHUNKS_COLLECTION=kb_chunks
EMBEDDING_DIM=1024

# MongoDB
MONGO_URL=mongodb://localhost:27017
MONGO_DB_NAME=kb002

# MinIO
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin

# 重排序模型
BGE_RERANKER_LARGE=/path/to/bge-reranker-large
BGE_RERANKER_DEVICE=cpu

# MCP 联网搜索
MCP_DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/sse
```

### 3. 下载模型

```bash
python app/tool/download_bgem3.py
python app/tool/download_reranker.py
```

### 4. 启动服务

```bash
# 启动导入服务 (端口 8000)
python -m app.import_process.api.file_import_service

# 启动查询服务 (端口 8001)
python -m app.query_process.api.query_service
```

## API 接口

### 查询服务 (:8001)

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/query` | 查询接口 `{query, session_id?, is_stream?}` |
| GET | `/stream/{session_id}` | SSE 流式结果推送 |
| GET | `/history/{session_id}` | 查询会话历史 |
| DELETE | `/history/{session_id}` | 清除会话历史 |
| GET | `/chat.html` | 查询前端页面 |

### 导入服务 (:8000)

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/upload` | 文件上传（支持多文件批量） |
| GET | `/status/{task_id}` | 任务进度查询 |
| GET | `/import.html` | 导入管理前端页面 |

### 查询请求示例

```json
{
  "query": "HAK 180 烫金机怎么设置温度？",
  "session_id": "user_001",
  "is_stream": true
}
```

### SSE 事件格式

```
data: {"type": "delta", "delta": "HAK 180 烫金机的温度设置..."}

data: {"type": "task_status", "node": "node_search_embedding", "status": "done"}

data: {"type": "final", "answer": "完整答案...", "status": "completed", "image_urls": [...]}
```

## 核心设计

### 商品名智能确认

```
用户问题 "这个多少钱？"
        │
        ▼
  加载历史会话 → LLM 提取商品名 → Milvus 向量匹配
        │
        ├─ 唯一匹配 → 确认商品名，继续检索
        ├─ 多候选   → 反问用户 "您是想问：华为P60 128G、华为P60 Art？"
        └─ 无匹配   → 拒绝回答 "抱歉，未找到相关产品"
```

### HyDE 假设文档检索

```
用户问题 → LLM 生成假设性回答文档 → 对假设文档向量化 → Milvus 检索
                                                    │
    缓解短查询与长文档在语义空间不匹配的问题 ←────────┘
```

### MCP 异步联网搜索

```
同步节点函数 → asyncio.run(mcp_call(query)) → SSE 协议连接百炼 MCP
                                                    │
                                    bailian_web_search(query, count=5)
                                                    │
                                    解析 JSON → 结构化 [{title, url, snippet}]
```

### 动态 TopK 断崖截断

```
Rerank 得分: [0.95, 0.88, 0.82, 0.31, 0.15, ...]
                                   ↑
                          断崖! gap=0.51 > 0.5
                                   │
                                   ▼
                          截断保留前 3 条 (TopK=3)
```

## 设计亮点

- **LangGraph 有状态工作流**：8 个独立节点 + 条件路由 + 并行执行，流程清晰可扩展
- **三级检索排序**：多路召回 → RRF 融合 → BGE-Reranker 重排序，精准度逐级提升
- **稠密+稀疏混合检索**：BGE-M3 同时生成稠密和稀疏向量，兼顾语义理解和关键词匹配
- **动态 TopK 截断**：断崖阈值检测，避免机械取前 N 条，保留语义相关的连续文档
- **异构数据源统一**：Milvus 本地知识库 + MCP 联网搜索结果标准化合并，支持多源溯源
- **SSE 流式响应**：查询过程实时推送节点进度 + 增量答案，提升用户体验
- **会话级历史管理**：MongoDB 持久化对话记录，支持多轮上下文理解
- **完整导入流水线**：PDF 解析 → MD 转换 → 文档分块 → 项目名识别 → BGE 向量化 → Milvus 入库

## 许可证

本项目仅供学习交流使用。
