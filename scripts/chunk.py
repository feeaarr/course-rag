import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import CHUNK_REPORT_FILE, CHUNKS_FILE, INGESTED_FILE
from app.ingest.chunker import chunk_block


def load_blocks() -> list[dict[str, Any]]:
    with INGESTED_FILE.open(encoding="utf-8") as source:
        return [
            json.loads(line)
            for line in source
            if line.strip()
        ]


def chunk() -> int:
    blocks = load_blocks()
    all_chunks: list[dict[str, Any]] = []

    print(f"输入文件: {INGESTED_FILE}")
    print(f"输入块数: {len(blocks)}\n")

    for block in blocks:
        all_chunks.extend(chunk_block(block))

    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_FILE.open("w", encoding="utf-8") as output:
        for item in all_chunks:
            output.write(json.dumps(item, ensure_ascii=False) + "\n")

    block_counts = Counter(block["doc_id"] for block in blocks)
    chunk_counts = Counter(item["doc_id"] for item in all_chunks)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_file": str(INGESTED_FILE.relative_to(PROJECT_ROOT)),
        "total_blocks": len(blocks),
        "total_chunks": len(all_chunks),
        "documents": [
            {
                "doc_id": doc_id,
                "blocks": block_counts[doc_id],
                "chunks": chunk_counts[doc_id],
            }
            for doc_id in sorted(block_counts)
        ],
    }
    CHUNK_REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"共生成 {len(all_chunks)} 个 chunk")
    print(f"输出文件: {CHUNKS_FILE}")
    print(f"切分报告: {CHUNK_REPORT_FILE}\n")

    for doc_id in sorted(block_counts):
        print(
            f"  {doc_id}: "
            f"{block_counts[doc_id]} blocks -> "
            f"{chunk_counts[doc_id]} chunks"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(chunk())
