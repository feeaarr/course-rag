from __future__ import annotations

import time
from typing import Any

from app.embed.embedder import embed_query
from app.generation.citation import (
    extract_citation_indices,
    resolve_citations,
    validate_citation_ids,
)
from app.generation.llm import chat
from app.generation.prompt import MAX_EVIDENCE_NUM, build_messages
from app.retrieval.vector_store import search

REFUSAL_TEXT = "根据提供的资料无法回答该问题。"
REFUSAL_MARKERS = (
    "无法回答",
    "无法根据",
    "无法从提供",
    "没有提供",
    "资料中没有",
    "未提及",
)
REFUSAL_HEAD_CHARS = 80


def is_refusal(answer: str) -> bool:
    head =answer.strip()[:REFUSAL_HEAD_CHARS]
    return any(marker in head for marker in REFUSAL_MARKERS)

def answer_question(question: str, top_k: int =5)-> dict[str,Any]:
    started =time.perf_counter()
    query_vector=embed_query(question)
    hits = search(query_vector, top_k=top_k)
    if not hits:
        return {
            "answer": REFUSAL_TEXT,
            "citations": [],
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "refused": True,
            "invalid_citation_ids": [],
        }

    messages=build_messages(question,hits)
    answer = chat(messages)

    cited_ids = extract_citation_indices(answer)
    n_evidence =min(len(hits),MAX_EVIDENCE_NUM)
    valid_ids,invalid_ids = validate_citation_ids(cited_ids,n_hits=n_evidence)

    resolved = resolve_citations(valid_ids,hits)
    citations: list[dict[str, Any]] = []
    for item in resolved:
        hit = hits[item["id"] - 1]
        citations.append(
            {
                "id": item["id"],                          # 引用编号
                "source": item["source"],                  # 来源文件/路径
                "title": item["title"],                    # 文档标题
                "section": item["section"],                # 章节
                "page": item["page"],                      # 页码
                "score": round(float(hit["score"]), 4),    # 检索相似度分数，保留4位小数
                "chunk_id": item["chunk_id"],              # 文本块 ID
                "doc_id": item["doc_id"],                  # 文档 ID
            }
        )

    # 第七步：返回结构化结果
    return {
        "answer": answer,                                  # LLM 原始回答
        "citations": citations,                            # 已解析的引用列表
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),  # 总耗时（毫秒）
        "refused": is_refusal(answer),                     # 是否判定为拒答
        "invalid_citation_ids": invalid_ids,               # 无效引用编号（可用于调试/告警）
    }