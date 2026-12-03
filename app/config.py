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
CHUNKS_DIR = DATA_DIR / "chunks"
CHUNKS_FILE = CHUNKS_DIR / "chunks.jsonl"
CHUNK_REPORT_FILE = CHUNKS_DIR / "chunk_report.json"

# 切分参数
CHUNK_MIN_CHARS = 300
CHUNK_MAX_CHARS = 800
CHUNK_OVERLAP = 80
CHUNK_MIN_FRAGMENT = 100