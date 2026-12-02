# Course RAG

基于 Stanford CS336 课程材料和 Dive into Deep Learning（D2L）的课程知识库问答项目。

当前阶段：**Day 1 — 仓库脚手架与语料入库**。目标是完成语料清单、PDF/Markdown
解析，并输出带文件名、页码和标题的 JSONL 文本块。

## 目录结构

```text
course-rag/
├── app/
│   ├── __init__.py
│   ├── config.py
│   └── ingest/
│       ├── __init__.py
│       └── chunker.py
├── data/
│   ├── corpus_manifest.jsonl    # 语料入库清单，提交到 Git
│   ├── docs/                    # 原始文档，本地保存，不提交
│   └── indexes/                 # 解析产物，本地生成，不提交
├── scripts/
│   └── ingest.py
├── tests/
│   └── test_ingest.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## 语料来源与版权

当前语料共 15 个文档：

- 5 个 Stanford CS336 Spring 2025 lecture PDF；
- 10 个 D2L Markdown 章节。

`data/docs/` 中的原始材料只用于本地学习，已由 `.gitignore` 排除，不应提交到公开
仓库。每个文档的来源和使用说明记录在 `data/corpus_manifest.jsonl` 中。

## 环境

```bash
cd /workspace/course-rag
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## 语料清单

`data/corpus_manifest.jsonl` 每行对应一个源文档：

```json
{
  "doc_id": "cs336_lecture_03_architecture",
  "file_name": "cs336_lecture_03_architecture.pdf",
  "format": "pdf",
  "title": "CS336 Lecture 3: Architecture and Training",
  "origin_url": "https://github.com/stanford-cs336/spring2025-lectures",
  "license_note": "Stanford CS336 Spring 2025 course material; local use only; do not redistribute.",
  "sha256": "...",
  "expected_page_count": 68
}
```

清单中的 `sha256` 和 `expected_page_count` 会在入库时校验。源文件被替换或 PDF
页数变化时，入库会直接失败，避免静默写入不一致的数据。

## 运行入库

```bash
cd /workspace/course-rag
source .venv/bin/activate
python scripts/ingest.py
```

输出：

```text
data/indexes/ingested.jsonl
data/indexes/ingest_report.json
```

每个文本块包含：

```json
{
  "block_id": "cs336_lecture_03_architecture:p001",
  "doc_id": "cs336_lecture_03_architecture",
  "source": "cs336_lecture_03_architecture.pdf",
  "page": 1,
  "title": "CS336 Lecture 3: Architecture and Training",
  "section": null,
  "text": "..."
}
```

Markdown 的 `page` 为 `null`，`section` 保存标题层级路径。PDF 的 `page` 是真实
页码，`section` 当前为 `null`。

## 测试

```bash
pytest -q
```

测试覆盖 Markdown 标题解析、PDF 页码与空白页、文本块元数据和清单重复 ID 校验。

## Day 1 验收

```text
文档数: 15
文本块: 370
PDF 块: 279
Markdown 块: 91
title 缺失: 0
空文本: 0
```

## 后续阶段

Day 2 将新增 `app/ingest/chunker.py`，把当前文本块进一步切分为适合检索的 chunk，
并生成 `data/indexes/chunks.jsonl`。
