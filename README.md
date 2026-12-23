# Course RAG

基于 Stanford CS336 课程材料与 Dive into Deep Learning（D2L）章节的课程知识库问答系统：
PDF/Markdown 解析 → 结构化切分 → BGE-M3 向量检索 → 带引用的 LLM 回答，提供 FastAPI 服务。

## 架构

```text
                       离线索引（一次性）
data/docs/ + corpus_manifest.jsonl
        │ scripts/ingest.py
        ▼
data/indexes/ingested.jsonl        370 个文本块（页码 / 章节 / 标题）
        │ scripts/chunk.py
        ▼
data/indexes/chunks.jsonl          656 个 chunk（<=800 字符，overlap 80）
        │ scripts/build_index.py  (BGE-M3, L2 归一化)
        ▼
data/indexes/faiss.index + index_meta.json

                       在线问答
问题 → embed_query → FAISS Top-5 → Prompt([1]..[5] 证据)
     → LLM → 引用解析/校验 → 回答 + 参考来源
```

## 目录结构

```text
course-rag/
├── app/
│   ├── config.py                路径与常量
│   ├── main.py                  FastAPI 入口
│   ├── api/
│   │   ├── schemas.py           请求/响应模型
│   │   └── routes.py            /health /query /documents/upload /index/build
│   ├── ingest/
│   │   ├── chunker.py           文本切分（纯函数）
│   │   └── pipeline.py          ingest → chunk → embedding → faiss
│   ├── embed/embedder.py        BGE-M3 批量编码（L2 归一化）
│   ├── retrieval/vector_store.py FAISS 建库/保存/加载/检索
│   └── generation/
│       ├── prompt.py            证据编号与 Prompt 模板
│       ├── llm.py               OpenAI 兼容客户端
│       ├── citation.py          引用提取/校验/来源解析
│       └── service.py           问答编排（API 与 CLI 共用）
├── scripts/
│   ├── ingest.py                原始文档 → blocks
│   ├── chunk.py                 blocks → chunks
│   ├── build_index.py           chunks → faiss.index
│   ├── search.py                命令行检索 Top-5
│   ├── ask.py                   命令行问答
│   └── run_eval.py              评测 10 个问题并生成报告
├── data/
│   ├── corpus_manifest.jsonl    语料清单（提交到 Git）
│   ├── docs/                    原始文档（不提交）
│   ├── indexes/                 索引产物（不提交）
│   └── eval/                    评测问题、结果、汇总
├── docs/failure_cases.md        失败案例与归因
├── tests/                       pytest（14 个用例）
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## 语料与版权

- 5 个 Stanford CS336 Spring 2025 lecture PDF；
- 10 个 D2L Markdown 章节。

`data/docs/` 已由 `.gitignore` 排除，仅本地使用；来源记录在
`data/corpus_manifest.jsonl`（含 `sha256` 与 `expected_page_count`，入库时会校验）。

## 快速启动（Docker）

```bash
git clone <repo> course-rag && cd course-rag
cp .env.example .env          # 填写 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL

# 放入原始文档（参见下一节）
docker compose up --build -d

curl http://localhost:8000/health
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"多头注意力为什么要拆成多个头？","top_k":5}'
```

打开 `http://localhost:8000/docs` 可看到全部接口。

## 快速启动（本地）

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

python scripts/ingest.py
python scripts/chunk.py
python scripts/build_index.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 放入文档与建索引

1. 把 `.pdf` / `.md` 放入 `data/docs/`，文件名即 `doc_id`（如 `cs336_lecture_03_architecture.pdf`）。
2. 每个文件需在 `data/corpus_manifest.jsonl` 中登记一行：
   `doc_id / file_name / format / title / origin_url / license_note / sha256 / expected_page_count`。
   入库时会校验文件名、格式、SHA256 与 PDF 页数，不一致直接报错。
3. 建索引：

```bash
python scripts/ingest.py
python scripts/chunk.py
python scripts/build_index.py
```

或通过 API：`POST /index/build`（会依次执行上面三步，并在进程内加锁）。

改动了某个文档后，需同步更新 manifest 中的 `sha256` 并重新建索引。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查：`index_ready`、`chunks`、`index_count` |
| POST | `/query` | 请求 `{"question": "...", "top_k": 5}`；返回 `answer`、`citations`、`latency_ms`、`refused`、`invalid_citation_ids` |
| POST | `/documents/upload` | multipart 上传 `.pdf` / `.md`，写入 `data/docs/` 并追加 manifest |
| POST | `/index/build` | 重建索引，返回 documents / blocks / chunks / index_count / index_dim |

`/query` 的 `top_k` 限制为 1–5：Prompt 最多只放 5 条证据。

## 评测

评测集：`data/eval/questions_v0.jsonl`（10 题：5 answerable + 3 multi_hop + 2 unanswerable）

```bash
python scripts/run_eval.py
```

当前基线（`data/eval/eval_report.json`）：

| 指标 | 数值 |
|---|---|
| total_questions | 10 |
| hit_rate_at_5 | 0.75 |
| recall_at_5 | 0.5833 |
| gold_coverage_at_5 | 0.60 |
| mrr_at_5 | 0.6042 |
| answerable_refused | q002, q005 |
| unanswerable_refusal_accuracy | 1.0 |
| hallucinated_on_unanswerable | 0 |
| invalid_citation_questions | 0（修复后） |
| llm_errors | 0 |

`hit_rate_at_5` 表示至少命中一个 gold chunk 的可回答问题比例；`recall_at_5`
表示每题 gold chunk 召回率的宏平均；`gold_coverage_at_5` 表示全部 gold chunk
上的微平均覆盖率；`mrr_at_5` 中未命中的问题按 0 计入。

测试：`pytest -q` → 14 passed（ingest / chunker / API）。

## 已知问题

详见 `docs/failure_cases.md`：

- **q005（检索未召回 + 图片页限制）**：MoE 稀疏门控/负载均衡问题，Top-5 全是字面相近的页
  （p23/p42/p41/p37/p35），可读证据 p24/p28 未召回。`p31` 正文为图片，PDF 文本层只提取到
  标题，已从文本 RAG 的 gold 中排除；后续如要覆盖该页需引入 OCR。PDF 单页短、术语密集，
  纯向量检索对术语级匹配不够。
- **q002（关键 chunk 未召回）**：只有公式块进入 Top-5，解释“除以 sqrt(d)”的 chunk 未进入，模型忠实拒答。
- 未做 BM25 混合检索、RRF 融合、reranker。
- `top_k` 上限 5 由 Prompt 的证据数决定。

## 下一步

1. BM25（rank-bm25 + jieba）与向量各取 Top-20，RRF 融合；
2. 加 BGE reranker 重排到 Top-5；
3. 扩充评测集到 100–150 条，加入引用准确率；
4. 多轮对话与 SQLite 持久化。