# 星河优选 · 智能客服系统

> 生产实习 · 第一周「初期项目整合」作业  
> 技术栈：**Streamlit + LangChain + ChromaDB + BGE 中文向量模型 + 本地 Qwen2.5-1.5B-Instruct**

这是一个可离线运行、可追溯来源的智能客服 RAG 项目。系统以虚构的「星河优选」电商平台为业务背景，围绕订单支付、配送物流、退换退款、质量保修、会员权益、发票凭证、账户安全、人工服务 8 类客服知识，完成「文档入库 → 向量检索 → 增强提示词 → 生成回答 → 引用来源」的完整流程。

![Streamlit 智能客服主页面](docs/screenshots/01_streamlit前端主页面.png)

## 一、作业要求与交付物对照

| 作业要求 | 本项目交付 | 位置 |
|---|---|---|
| 1、**Streamlit 前端主页面**（截图一张） | 星河优选智能客服主页面（含 RAG 在线状态、客服知识 KPI、示例问题、聊天输入框） | [01_streamlit前端主页面.png](docs/screenshots/01_streamlit前端主页面.png) |
| 2、**RAG 知识库对话记录**（截图一张） | 持久化 RAG 对话记录页面：3 轮真实问答、检索依据、相似度、耗时 | [02_RAG知识库对话记录.png](docs/screenshots/02_RAG知识库对话记录.png) |
| 3、**向量知识库 embedding_metadata 数据**（截图一张） | 实时只读查询 Chroma SQLite 的 `embedding_metadata` 表：33 条向量、396 行元数据、12 个字段 | [03_向量知识库embedding_metadata数据.png](docs/screenshots/03_向量知识库embedding_metadata数据.png) |
| **提交 Git 仓库地址** | 已推送至 GitHub `main` 分支：<https://github.com/luchi0102/first-week> | [提交说明](提交说明.md) |

### 作业截图 2：RAG 知识库对话记录

![RAG 知识库对话记录](docs/screenshots/02_RAG知识库对话记录.png)

### 作业截图 3：向量知识库 embedding_metadata 数据

![向量知识库 embedding_metadata 数据](docs/screenshots/03_向量知识库embedding_metadata数据.png)

> 三张图片均由 [scripts/take_screenshots.py](scripts/take_screenshots.py) 启动真实 Streamlit 页面后用 Edge 浏览器截取，不是后期合成的示意图。截图 2 的 3 轮会话由 [scripts/run_demo.py](scripts/run_demo.py) 调用真实 `RAGPipeline.ask()` 生成后写入 SQLite；截图 3 的表格直接查询自 `data/chroma/chroma.sqlite3`。

## 二、系统功能

- **智能客服**：欢迎主页、知识库状态与指标、4 个可点击的示例问题、自由输入框。点击示例问题或输入问题后，真正执行向量检索、增强提示词与本地 Qwen 生成；每个新会话永久写入 SQLite。
- **RAG 对话记录**：左侧按更新时间列出历史会话，右侧完整回放问题、回答、检索依据、余弦相似度、chunk_id 与耗时。每轮问答都保存 4 条命中片段的结构化 JSON，刷新或重启不丢失。
- **知识库**：展示 8 篇 Markdown 文档的标题、分类、字符数、块数和 MD5，支持选择文档查看原文；同时展示分块、重叠、Top-K 与相似度阈值。
- **向量库数据**：只读直连 Chroma SQLite，实时查询 `embedding_metadata`。支持「业务元数据 / 全部字段 / 单字段」、键值视图 / 原始六列、显示行数切换，并可透视查看每个文本块的来源、章节与 chunk 编号。
- **回答可追溯**：提示词要求只依据检索资料作答；回答下方单独展示检索来源和相似度，可展开查看命中片段原文。低于相似度阈值时不调用大模型，直接给出转人工提示，避免无依据编造。
- **完全可离线**：默认使用本地 BGE + Qwen，无需 API Key；也支持通过 `.env` 切换 DeepSeek 等 OpenAI 兼容接口。

## 三、快速开始

环境：Windows 11、Python 3.11（实测 3.11.2）。使用 GPU（实测 RTX 4060 Laptop 8GB）更快；没有 GPU 时 `CS_DEVICE=cpu` 也可运行，只是生成较慢。

```powershell
# 1. 在项目根目录创建并安装依赖（国内网络可加清华镜像 -i）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 下载本地模型：BGE 约 95 MB，Qwen2.5-1.5B 约 3.1 GB
.\.venv\Scripts\python.exe scripts\download_models.py

# 3. 配置（默认值即可直接运行；如需修改模型路径或 API，再编辑 .env）
Copy-Item .env.example .env

# 4. 启动 Streamlit 智能客服
.\.venv\Scripts\python.exe -m streamlit run app.py
```

也可以在完成依赖与模型准备后双击 [start.bat](start.bat)，然后在浏览器打开 <http://127.0.0.1:8501>。

仓库中已经包含构建好的 `data/chroma/chroma.sqlite3` 索引与演示对话 `data/chat_history.sqlite3`，下载模型并安装依赖后即可直接运行。**只有在修改知识库文档后才需要重建索引：**

```powershell
.\.venv\Scripts\python.exe scripts\build_index.py
```

`build_index.py` 会重建 `xinghe_customer_service` collection 并更新 `data/index_manifest.json`，不会修改对话记录。

### 在本工作区直接运行

本工作区上一阶段已经下载了模型并位于相邻的 `rag项目/models`，当前目录的 `.env` 已临时指向它们（`.env` 被 `.gitignore` 忽略，不会进入仓库）。在当前电脑上可以直接：

```powershell
cd 智能客服系统
.\start.bat
```

若 `.venv` 不存在，`start.bat` 会回退到 `..\rag项目\.venv`；正式复现或换电脑时请按上面的步骤创建本项目的 `.venv` 并下载模型。

## 四、三张截图的复现方法

```powershell
# 重新生成「真实 RAG 演示对话」（会重跑本地模型并更新 4 个 demo 会话；不影响其他会话）
.\.venv\Scripts\python.exe scripts\run_demo.py

# 生成三张最终截图（自动启动临时 Streamlit 8770 端口，用 Edge / 可按需安装 Chromium）
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts\take_screenshots.py
```

`run_demo.py` 的输出日志保存在 `outputs/demo_run.txt`，结构化原始结果（问题、回答、Top-K 片段、相似度、耗时）保存在 `outputs/demo_results.json`，并同时写入 `data/chat_history.sqlite3`。当前 `demo-return` 会话的 3 轮问答为：

1. 衣服不合适，自签收次日起几天内可以申请七天无理由退货？→ 自签收次日起 7 个自然日内，商品完好且不影响二次销售的，可申请七天无理由退货。
2. 微信支付的退款审核通过后，一般多久能到账？→ 一般在 1 至 3 个工作日内到账。
3. 商品有质量问题，退换货的寄回运费由谁承担？→ 由平台承担。

## 五、RAG 流程与技术实现

```text
knowledge_base/*.md（8 篇客服知识文档，8 个分类）
    │  LangChain DirectoryLoader + TextLoader
    ▼
MarkdownHeaderTextSplitter（按 H1/H2 保留 title、section）
    │  RecursiveCharacterTextSplitter(chunk_size=320, overlap=48)
    ▼
33 个文本块（附加 source/title/section/category/chunk_id/chunk_no/
           start_index/content_hash/doc_md5/doc_type/indexed_at）
    │  bge-small-zh-v1.5：512 维、归一化
    ▼
ChromaDB PersistentClient（collection=xinghe_customer_service，cosine）
    │  用户问题向量化 → similarity_search_with_score(k=4)
    ▼
余弦相似度 = 1 - Chroma 余弦距离；过滤 score < CS_MIN_SIMILARITY(0.40)
    │  ChatPromptTemplate：System 约束 + 单样本示例 + 最近对话 + 编号资料 + 问题
    ▼
本地 Qwen2.5-1.5B-Instruct 生成回答
    │  清理偶发的引用编号；引用来源由结构化检索结果单独、准确展示
    ▼
Streamlit 回答 + 知识依据（来源/章节/相似度/chunk_id）+ 可展开命中片段
    │  同步写入 SQLite：会话、用户问题、客服回答、引用 JSON、耗时
    ▼
RAG 知识库对话记录页面（历史回放）
```

主要代码：

| 模块 | 作用 |
|---|---|
| [customer_service/config.py](customer_service/config.py) | 读取 `.env` 与 `CS_*` 环境变量，路径、模型参数、阈值校验 |
| [customer_service/llm.py](customer_service/llm.py) | BGE 向量模型、本地 Qwen `ChatHuggingFace`、可选 OpenAI 兼容接口 |
| [customer_service/indexer.py](customer_service/indexer.py) | 文档加载、Markdown 分节 + 递归切割、元数据附加、Chroma 持久化 |
| [customer_service/pipeline.py](customer_service/pipeline.py) | Top-K 余弦检索、增强提示词、防编造约束、低置信度拒答、回答清理 |
| [customer_service/history.py](customer_service/history.py) | SQLite 会话/消息/引用持久化，对话记录统计 |
| [customer_service/vector_admin.py](customer_service/vector_admin.py) | 只读查询 Chroma 的 `embedding_metadata` 六列与业务键值视图 |
| [app.py](app.py) | Streamlit 四页面、定制化 UI、交互回调、缓存与错误处理 |
| [scripts/build_index.py](scripts/build_index.py) | 一键重建 Chroma 索引并输出索引清单 |
| [scripts/run_demo.py](scripts/run_demo.py) | 真实运行 RAG 对话并写入持久化会话记录与日志 |
| [scripts/take_screenshots.py](scripts/take_screenshots.py) | 自动启动 Streamlit、Edge 浏览器截图三张作业图片 |
| [scripts/download_models.py](scripts/download_models.py) | 从 ModelScope 分片下载并 SHA-256 校验模型 |

## 六、`embedding_metadata` 数据说明

ChromaDB 的持久化库 `data/chroma/chroma.sqlite3` 中，`embeddings` 保存向量记录，`embedding_metadata` 以「一行一个字段」的键值结构保存每个向量的元数据；`embeddings.segment_id` → `segments.collection` → `collections.name` 可定位到 `xinghe_customer_service` collection。本项目每个文本块写入 12 个字段，共 **33 × 12 = 396 行**；Vector 库页面默认过滤 Chroma 自动保存的 `chroma:document`，展示其余 **363 行业务元数据**（键值视图中包含 11 个业务字段 × 33 块）。

| key | 示例 | 说明 |
|---|---|---|
| `source` | `03_退换货与退款.md` | 来源文件名 |
| `title` | `星河优选客服知识库：退换货与退款` | 文档标题 |
| `section` | `四、退款到账时间` | H2 章节 |
| `category` | `退换退款` | 客服业务分类 |
| `chunk_id` | `cs-013` | 文本块全局唯一编号，也是 Chroma 向量 ID |
| `chunk_no` | `13` | 文本块全局序号（整数） |
| `start_index` | `0` | 在章节中的起始位置（整数） |
| `content_hash` | `…`（32 位） | 文本块内容 MD5，用于去重/校验 |
| `doc_md5` | `…`（32 位） | 源文档 MD5，可判断文档版本 |
| `doc_type` | `客服知识库` | 数据来源类型 |
| `indexed_at` | `2026-12-26 19:34:52` | 最近一次构建索引时间 |
| `chroma:document` | 正文 | Chroma 自动写入的文本块全文（默认页面视图中过滤） |

`data/index_manifest.json` 保存本次构建的 8 篇文档、33 个文本块、512 维、396 行 `embedding_metadata` 等统计。自动化测试会检查文档数、块数、字段完整性、SQLite 元数据行数与只读查询结果。

## 七、配置项

`.env.example` 已列出所有可选项；`.env` 不进入 Git。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CS_LLM_PROVIDER` | `local` | `local` 本地 Qwen；`api` 用 OpenAI 兼容接口（如 DeepSeek） |
| `CS_API_KEY` / `CS_API_MODEL` / `CS_API_BASE_URL` | 空 / `deepseek-chat` / `https://api.deepseek.com/v1` | 仅 `api` 模式使用；也可用 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` 环境变量 |
| `CS_EMBEDDING_MODEL` | `models/bge-small-zh-v1.5` | 本地 BGE 模型目录 |
| `CS_LOCAL_MODEL` | `models/Qwen2.5-1.5B-Instruct` | 本地 Qwen 模型目录 |
| `CS_CHROMA_DIR` | `data/chroma` | Chroma 持久化目录 |
| `CS_CHROMA_COLLECTION` | `xinghe_customer_service` | collection 名称 |
| `CS_HISTORY_DB` | `data/chat_history.sqlite3` | 对话记录 SQLite 文件 |
| `CS_CHUNK_SIZE` / `CS_CHUNK_OVERLAP` | `320` / `48` | 文本块长度与重叠字符数 |
| `CS_TOP_K` | `4` | 向量检索返回的候选数量 |
| `CS_MIN_SIMILARITY` | `0.40` | 最低余弦相似度阈值，低于阈值直接返回转人工提示 |
| `CS_MAX_NEW_TOKENS` | `280` | 本地模型最大生成 token |
| `CS_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |

## 八、项目结构

```text
智能客服系统/
├── app.py                          # Streamlit 主入口（四个页面）
├── start.bat                       # Windows 一键启动
├── requirements.txt                # 运行依赖
├── requirements-dev.txt            # pytest / playwright
├── pytest.ini
├── .env.example                    # 环境变量示例（不含密钥）
├── .streamlit/config.toml          # Streamlit 主题与服务配置
├── README.md
├── customer_service/
│   ├── config.py
│   ├── llm.py
│   ├── indexer.py
│   ├── pipeline.py
│   ├── history.py
│   └── vector_admin.py
├── knowledge_base/                 # 8 篇星河优选客服知识库 Markdown
├── data/
│   ├── chroma/chroma.sqlite3       # ChromaDB 持久化：向量与 embedding_metadata
│   ├── chat_history.sqlite3        # SQLite 会话 / 消息 / 引用
│   └── index_manifest.json         # 索引构建统计
├── outputs/
│   ├── demo_run.txt                # 真实运行演示日志
│   └── demo_results.json           # 真实运行结构化结果
├── docs/screenshots/               # 三张作业截图
├── scripts/
│   ├── build_index.py
│   ├── run_demo.py
│   ├── take_screenshots.py
│   └── download_models.py
└── tests/
    ├── conftest.py
    ├── test_knowledge_and_metadata.py
    └── test_history_and_pipeline.py
```

未纳入版本控制的重型文件：`.venv/`（Python 依赖）、`models/`（约 3.2 GB 本地模型）、`.env`（本地配置）。模型可通过 `scripts/download_models.py` 一键重建，依赖由 `requirements.txt` 重建。

## 九、测试与已验证结果

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

当前实测：**8 passed**（约 1 秒）。覆盖：

- 8 篇文档加载、33 个文本块切割、12 个业务元数据字段、MD5 与唯一 `chunk_id`；
- `embedding_metadata` 的 33 条向量、512 维、396 行元数据、12 个 key，业务/全部/原始六列/透视查询；
- 索引清单与数据库统计一致；
- SQLite 会话创建、多轮追加、标题、引用 JSON、耗时、统计、级联删除与跨实例持久化；
- 假 LLM 驱动的 RAGPipeline：检索打分换算、增强提示词包含参考资料/问题/对话历史、引用编号清理、低相似度拒答；
- 通过 Playwright 在临时隔离数据库中实际点击了快捷问题并通过聊天输入框继续追问，确认回答写入 SQLite 且后续页面可读；
- 通过 Playwright 分别打开 4 个页面并截取最终三张图，显示正常、无控制台错误。

已在本机实测：`Streamlit 1.69.0`、`chromadb 1.5.9`、`langchain-core 1.9.6`、`langchain-huggingface 1.3.0`、`sentence-transformers 6.3.0`、`transformers 5.27.1`、`torch 2.14.0+cu126`。`data/chroma/chroma.sqlite3` 单独复制到新目录后重新加载，Top-2 检索仍命中 `02_配送与物流.md` 的运费标准与发货时间章节。

## 十、Git 仓库与提交

Git 仓库地址：**<https://github.com/luchi0102/first-week>**（公开仓库，默认分支 `main`）。

```powershell
git clone https://github.com/luchi0102/first-week.git
cd first-week
git log --oneline -3
```

仓库中的 `.gitignore` 已排除 `.venv/`、`models/`、`.env`、缓存与日志；Git 仓库包含源码、知识库、预构建 Chroma 数据、对话记录、三张截图与文档。详细清单、截图校验值和提交注意事项见 [提交说明.md](提交说明.md)。

## 十一、说明与边界

- 「星河优选」为教学演示用虚构电商平台；知识库中的金额、时效、电话、网址等均为演示设定，不代表真实企业制度。
- 默认本地生成模型为 1.5B 小参数模型，适合离线课程演示。它的归纳、多跳推理与拒答能力有限；本项目通过首轮检索阈值、严格提示词和独立依据展示降低编造风险，正式生产使用建议通过 `.env` 切换更强的在线模型，并增加人工转接、登录鉴权、限流与审计。
- 当前为单机本地演示：Streamlit 仅监听 `127.0.0.1`，不包含用户登录、多租户与线上支付。演示对话已经持久化在 `data/chat_history.sqlite3`，可重复查看。
- 截图 2 中每个回答下方只摘要展示 Top-1 依据，展开页或对话详情中可查看全部 4 条命中与相似度；「另有 3 条依据」表示原始检索保留的其余片段。
