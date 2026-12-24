import json
from pathlib import Path
from typing import Any

import pytest

from app.retrieval import bm25_store
from app.retrieval import hybrid as hybrid_module
from app.retrieval.bm25_store import build_bm25_index, tokenize
from app.retrieval.hybrid import rrf_fuse


def _chunk(chunk_id: str, text: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "block_id": f"{chunk_id}:block",
        "doc_id": "sample",
        "source": "sample.md",
        "title": "Sample",
        "section": None,
        "page_start": None,
        "page_end": None,
        "chunk_index": 1,
        "text": text,
    }


def _hit(chunk_id: str, score: float) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "score": score,
        "source": "sample.md",
    }


def test_tokenize_keeps_technical_terms_and_chinese_words() -> None:
    tokens = tokenize("缩放点积注意力 sqrt(d_k) 和 Skip-gram")

    assert "sqrt" in tokens
    assert "d_k" in tokens
    assert "d" in tokens
    assert "k" in tokens
    assert "skip-gram" in tokens
    assert "skip" in tokens
    assert "注意力" in tokens


def test_bm25_index_ranks_relevant_chunk_first() -> None:
    chunks = [
        _chunk("c1", "scaled dot product attention uses sqrt(d_k)"),
        _chunk("c2", "word2vec has CBOW and skip-gram models"),
        _chunk("c3", "multi-head attention computes each head in parallel"),
    ]
    index = build_bm25_index(chunks)

    scores = index.get_scores(tokenize("sqrt d_k scaled attention"))
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]


def test_bm25_search_returns_metadata_and_respects_top_k(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    chunks = [
        _chunk("c1", "scaled dot product attention uses sqrt(d_k)"),
        _chunk("c2", "word2vec has CBOW and skip-gram models"),
        _chunk("c3", "convolutional networks use pooling layers"),
        _chunk("c4", "recurrent networks process tokens sequentially"),
        _chunk("c5", "decision trees split features by impurity"),
    ]
    chunks_path.write_text(
        "\n".join(json.dumps(item) for item in chunks) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(bm25_store, "CHUNKS_FILE", chunks_path)
    monkeypatch.setattr(bm25_store, "_bm25_index", None)
    monkeypatch.setattr(bm25_store, "_chunks", None)

    hits = bm25_store.search_bm25(
        "scaled dot product attention sqrt d_k",
        top_k=1,
    )

    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["score"] > 0
    assert hits[0]["source"] == "sample.md"
    assert hits[0]["text"] == chunks[0]["text"]


def test_rrf_fuse_merges_ranks_and_deduplicates() -> None:
    fused = rrf_fuse(
        vector_hits=[_hit("c1", 0.9), _hit("c2", 0.8)],
        bm25_hits=[_hit("c2", 5.0), _hit("c3", 4.0)],
        k=60,
        top_k=10,
    )

    assert [item["chunk_id"] for item in fused] == ["c2", "c1", "c3"]
    assert len({item["chunk_id"] for item in fused}) == 3
    assert fused[0]["vector_rank"] == 2
    assert fused[0]["bm25_rank"] == 1
    assert fused[0]["score"] == fused[0]["rrf_score"]


def test_rrf_fuse_handles_one_empty_ranking() -> None:
    fused = rrf_fuse(
        vector_hits=[],
        bm25_hits=[_hit("c1", 2.0)],
        top_k=5,
    )

    assert len(fused) == 1
    assert fused[0]["chunk_id"] == "c1"
    assert fused[0]["vector_rank"] is None
    assert fused[0]["bm25_rank"] == 1


def test_hybrid_search_combines_vector_and_bm25(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hybrid_module, "embed_query", lambda query: "vector")
    monkeypatch.setattr(
        hybrid_module,
        "vector_search",
        lambda query_vector, top_k: [_hit("c1", 0.9), _hit("c2", 0.8)],
    )
    monkeypatch.setattr(
        hybrid_module,
        "search_bm25",
        lambda query, top_k: [_hit("c2", 4.0), _hit("c3", 3.0)],
    )

    hits = hybrid_module.hybrid_search("query", top_k=2, candidate_k=2)

    assert [hit["chunk_id"] for hit in hits] == ["c2", "c1"]