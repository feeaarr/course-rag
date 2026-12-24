from __future__ import annotations

from typing import Any

from app.embed.embedder import embed_query
from app.retrieval.bm25_store import search_bm25
from app.retrieval.vector_store import search as vector_search

def rrf_fuse(
        vector_hits : list[dict[str,Any]],
        bm25_hits:list[dict[str,Any]],
        k: int = 60,
        top_k: int =20,
) -> list[dict[str, Any]]:
    if k <=0:
        raise ValueError(f"RRF k必须大于0，收到{k}")
    if top_k <=0:
        return []
    fused: dict[str, dict[str, Any]] = {}
    for source,hits in (("vector",vector_hits),("bm25",bm25_hits)):
        for rank,hit in enumerate(hits,start=1):
            chunk_id = hit["chunk_id"]

            if chunk_id not in fused:
                fused[chunk_id] = {
                    **hit,                    # 展开原始命中字段（如 text、title 等）
                    "rrf_score": 0.0,         # RRF 累加得分，初值 0
                    "vector_rank": None,      # 在向量检索中的名次（没出现则保持 None）
                    "vector_score": None,     # 向量检索原始分数
                    "bm25_rank": None,        # 在 BM25 中的名次
                    "bm25_score": None,       # BM25 原始分数
                }
            item =fused[chunk_id]
            item[f"{source}_rank"] = rank
            item[f"{source}_score"] = float(hit["score"])

            item["rrf_score"] += 1.0/(k+rank)

    ranked = sorted(
        fused.values(),
        key=lambda item: (-item["rrf_score"], item["chunk_id"]),
    )[:top_k]

    for item in ranked:
        item["score"] = item["rrf_score"]
    return ranked

def hybrid_search(
        query:str,
        top_k:int = 20,
        candidate_k: int =20,
        rrf_k: int = 60,
) -> list[dict[str,Any]]:
    if top_k> candidate_k:
        raise ValueError(f"top_k={top_k},不能大于candidate_k={candidate_k}")

    query_vector = embed_query(query)
    vector_hits = vector_search(query_vector,top_k=candidate_k)
    bm25_hits = search_bm25(query,top_k=candidate_k)

    return rrf_fuse(
        vector_hits=vector_hits,
        bm25_hits=bm25_hits,
        k=rrf_k,
        top_k=top_k,
    )