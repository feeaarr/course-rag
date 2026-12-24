from __future__ import annotations

import json
import logging
import re
from typing import Any

import jieba
from rank_bm25 import BM25Okapi

from app.config import CHUNKS_FILE

jieba.setLogLevel(logging.WARNING)

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[_/\-][A-Za-z0-9]+)*|[\u4e00-\u9fff]+"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_SPLIT_RE = re.compile(r"[_/\-]")
_bm25_index: BM25Okapi | None = None
_chunks: list[dict[str, Any]] | None = None

def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)

        if _CJK_RE.fullmatch(token):
            tokens.extend(
                part.lower()
                for part in jieba.cut_for_search(token)
                if part.strip()
            )
            continue

        token = token.lower()
        tokens.append(token)

        parts = [part for part in _SPLIT_RE.split(token) if part]
        if len(parts) > 1:
            tokens.extend(parts)

    return tokens

def build_bm25_index(chunks: list[dict[str , Any]]) -> BM25Okapi :
    if not chunks:
        raise ValueError("chunks None")
    tokenized = [tokenize(item["text"]) for item in chunks]

    return BM25Okapi(tokenized)

def _search_bm25_index(
    index : BM25Okapi,
    chunks:list[dict[str,Any]],
    query: str,
    top_k: int,
) -> list[dict[str,Any]]:
    if top_k <= 0:
        raise ValueError("top_k need > 0")
    query_tokens = tokenize(query)
    if not query_tokens :
        return []
    scores = index.get_scores(query_tokens)
    order = sorted(
        range(len(chunks)),
        key = lambda index:float(scores[index]),
        reverse= True,
    )

    hits : list[dict[str,Any]]=[]

    for index in order[:min(top_k,len(chunks))]:
        score = float(scores[index])

        if score<=0 :
            break
        chunk = chunks[index]

        hits.append(
            {
            "score": score,
            "chunk_id": chunk["chunk_id"],
            "block_id": chunk["block_id"],
            "doc_id": chunk["doc_id"],
            "source": chunk["source"],
            "title": chunk["title"],
            "section": chunk["section"],
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            }
        )
    return hits

def _load_chunks() ->list[dict[str,Any]]:
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"chunks not exist:{CHUNKS_FILE}")

    chunks:list[dict[str,Any]]= []

    with CHUNKS_FILE.open(encoding ="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    if not chunks:
        raise ValueError(f"chunks not exist:{CHUNKS_FILE}")

    return chunks

def _get_index() -> tuple[BM25Okapi,list[dict[str,Any]]]:
    global _bm25_index,_chunks
    if _bm25_index is None or _chunks is None:
        loaded_chunks = _load_chunks()
        _bm25_index=build_bm25_index(loaded_chunks)
        _chunks = loaded_chunks

    return _bm25_index,_chunks

def search_bm25(query: str, top_k: int =20) -> list[dict[str,Any]]:
    index, chunks = _get_index()
    return _search_bm25_index(index,chunks,query,top_k)



    

