from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

from app.config import (
    CHUNKS_FILE,
    EMBED_DIM,
    INGESTED_FILE,
    INGEST_REPORT_FILE,
    PROJECT_ROOT,
)
from app.embed.embedder import embed_documents
from app.retrieval.vector_store import build_index, save_index

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.chunk import chunk
from scripts.ingest import ingest

_REBUILD_LOCK = threading.Lock()

def _read_jsonl(path:Path) -> list[dict[str,Any]]:
    with path.open(encoding="utf-8") as source :
        return [json.loads(line) for line in source if line.strip()]

def _count_lines(path:Path) -> int:
    with path.open(encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())

def rebuild_index() -> dict[str, Any]:
    with _REBUILD_LOCK:
        ingest_rc = ingest()
        if ingest_rc != 0:
            raise RuntimeError(f"ingest 失败，返回码 {ingest_rc}")

        chunk_rc = chunk()
        if chunk_rc != 0:
            raise RuntimeError(f"chunk 失败，返回码 {chunk_rc}")

        chunks = _read_jsonl(CHUNKS_FILE)
        if not chunks:
            raise ValueError("chunks.jsonl 为空，无法建索引")

        texts = [item["text"] for item in chunks]
        vectors = embed_documents(texts)

        expected_shape = (len(chunks), EMBED_DIM)
        if vectors.shape != expected_shape:
            raise ValueError(
                f"向量 shape 不符合预期: {vectors.shape}, 期望 {expected_shape}"
            )

        index = build_index(vectors)
        save_index(
            index,
            meta_extra={
                "chunk_count": len(chunks),
                "embed_dim": int(vectors.shape[1]),
                "source": "api",
            },
        )

        report = json.loads(
            INGEST_REPORT_FILE.read_text(encoding="utf-8")
        )

        return {
            "documents": int(report["total_documents"]),
            "blocks": _count_lines(INGESTED_FILE),
            "chunks": len(chunks),
            "index_count": int(index.ntotal),
            "index_dim": int(index.d),
        }
