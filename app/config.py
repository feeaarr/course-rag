from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
INDEXES_DIR = DATA_DIR / "indexes"

MANIFEST_FILE = DATA_DIR / "corpus_manifest.jsonl"
INGESTED_FILE = INDEXES_DIR / "ingested.jsonl"
INGEST_REPORT_FILE = INDEXES_DIR / "ingest_report.json"

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown"}
