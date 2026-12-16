from typing import Any

from app.config import CHUNK_MAX_CHARS
from app.ingest.chunker import chunk_block


def _block(**overrides: Any) -> dict[str, Any]:
    block = {
        "block_id": "sample:p001",
        "doc_id": "sample",
        "source": "sample.pdf",
        "page": 1,
        "title": "Sample Title",
        "section": None,
        "text": "Short text.",
    }
    block.update(overrides)
    return block


def test_short_text_stays_single_chunk() -> None:
    chunks = chunk_block(_block())

    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "sample:p001:c001"
    assert chunks[0]["text"] == "Short text."
    assert chunks[0]["page_start"] == 1
    assert chunks[0]["page_end"] == 1


def test_long_text_respects_max_and_overlap() -> None:
    text = "这是一个用于测试切分边界的句子。" * 300
    chunks = chunk_block(_block(text=text))

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= CHUNK_MAX_CHARS for chunk in chunks)
    assert chunks[1]["text"][:20] in chunks[0]["text"]


def test_chunk_ids_are_unique_and_metadata_is_inherited() -> None:
    text = "This is a sentence. " * 500
    block = _block(
        block_id="cs336_lecture_03_architecture:p012",
        doc_id="cs336_lecture_03_architecture",
        source="cs336_lecture_03_architecture.pdf",
        page=12,
        title="CS336 Lecture 3: Architecture and Training",
        text=text,
    )

    chunks = chunk_block(block)
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert all(
        chunk["block_id"] == block["block_id"]
        and chunk["doc_id"] == block["doc_id"]
        and chunk["source"] == block["source"]
        and chunk["title"] == block["title"]
        and chunk["page_start"] == 12
        and chunk["page_end"] == 12
        for chunk in chunks
    )


def test_markdown_pages_remain_none() -> None:
    chunks = chunk_block(
        _block(
            block_id="d2l_transformer:s006",
            doc_id="d2l_transformer",
            source="d2l_transformer.md",
            page=None,
            title="The Transformer Architecture",
            section="The Transformer Architecture > Encoder",
        )
    )

    assert len(chunks) == 1
    assert chunks[0]["page_start"] is None
    assert chunks[0]["page_end"] is None
    assert chunks[0]["section"] == "The Transformer Architecture > Encoder"
