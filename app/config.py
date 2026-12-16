from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
INDEXES_DIR = DATA_DIR / "indexes"

MANIFEST_FILE = DATA_DIR / "corpus_manifest.jsonl"
INGESTED_FILE = INDEXES_DIR / "ingested.jsonl"
INGEST_REPORT_FILE = INDEXES_DIR / "ingest_report.json"

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown"}

#chunks
CHUNKS_DIR = INDEXES_DIR
CHUNKS_FILE = CHUNKS_DIR / "chunks.jsonl"
CHUNK_REPORT_FILE = CHUNKS_DIR / "chunk_report.json"

# 切分参数
CHUNK_MIN_CHARS = 300
CHUNK_MAX_CHARS = 800
CHUNK_OVERLAP = 80
CHUNK_MIN_FRAGMENT = 100

# ---- Day 3 新增：embedding 模型 ----
# bge-m3: 多语言、长文本（8192 token）、1024 维
EMBED_MODEL_NAME = "BAAI/bge-m3"
EMBED_DIM = 1024   # 和模型输出维度保持一致，下游建 faiss 索引时用

INDEX_FILE = INDEXES_DIR / "faiss.index"
INDEX_META_FILE = INDEXES_DIR / "index_meta.json"

EVAL_DIR = DATA_DIR / "eval"
EVAL_QUESTIONS_FILE = EVAL_DIR / "questions_v0.jsonl"
EVAL_RESULTS_FILE = EVAL_DIR / "results_v0.jsonl"
EVAL_REPORT_FILE = EVAL_DIR / "eval_report.json"