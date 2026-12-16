from __future__ import annotations

import re
from typing import Any

from app.config import CHUNK_MAX_CHARS, CHUNK_MIN_CHARS, CHUNK_OVERLAP

_BOUNDARY_CHARS = set("。！？.!?\n")


def _split_text(text: str) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= CHUNK_MAX_CHARS:
        return [text]

    boundaries = [
        index + 1
        for index, char in enumerate(text)
        if char in _BOUNDARY_CHARS
    ]
    chunks: list[str] = []
    start = 0

    while start < len(text):
        limit = start + CHUNK_MAX_CHARS
        if limit >= len(text):
            end = len(text)
        else:
            candidate = max(
                (
                    boundary
                    for boundary in boundaries
                    if start + CHUNK_MIN_CHARS <= boundary <= limit
                ),
                default=None,
            )
            end = candidate if candidate is not None else limit

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = end - CHUNK_OVERLAP
        start = next_start if next_start > start else end

    return chunks


def chunk_block(block: dict[str, Any]) -> list[dict[str, Any]]:
    parts = _split_text(block["text"])
    page = block["page"]

    return [
        {
            "chunk_id": f"{block['block_id']}:c{index:03d}",
            "block_id": block["block_id"],
            "doc_id": block["doc_id"],
            "source": block["source"],
            "title": block["title"],
            "section": block["section"],
            "page_start": page,
            "page_end": page,
            "chunk_index": index,
            "text": part,
        }
        for index, part in enumerate(parts, start=1)
    ]
