from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any

import faiss
import numpy as np

from app.config import (
    CHUNKS_FILE,
    EMBED_DIM,
    EMBED_MODEL_NAME,
    INDEX_FILE,
    INDEX_META_FILE,
    INDEXES_DIR,
)

def _sha256_of_file(path:str)->str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def _read_chunks()->list[dict[str,Any]]:
    chunks:list[dict[str,Any]]=[]
    with open(CHUNKS_FILE,"r",encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks

def _count_chunks() -> int:
    count = 0
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count

# ---------外部函数-----------

def build_index(
        vectors:np.ndarray,
)->faiss.Index:
    #校验
    if vectors.ndim!=2:
        raise ValueError(f"vectors 必须是 2-D，收到 shape={vectors.shape}")
    n,d=vectors.shape
    if n==0:
        raise ValueError("vectors 不能为空")
    if d!=EMBED_DIM:
        raise ValueError(f"vectors 的维度必须是 {EMBED_DIM}，收到 {d}")



    file_chunk_count = _count_chunks()
    if n!=file_chunk_count:
        raise ValueError(f"vectors 的行数 {n} 和 chunks 文件中的 chunk 数量 {file_chunk_count} 不一致")
    


    vecs=np.ascontiguousarray(vectors,dtype=np.float32)

    norms=np.linalg.norm(vecs,axis=1)
    if not np.allclose(norms,1.0,atol=1e-3):
        raise ValueError("vectors 必须是归一化的向量")

    index=faiss.IndexFlatIP(d)
    index.add(vecs)
    return index


def save_index(
        index:faiss.Index,
        meta_extra:dict[str,Any]| None = None,
) -> None:
    file_count = _count_chunks()
    if index.ntotal != file_count:
        raise ValueError(
            f"拒绝落盘：index.ntotal={index.ntotal} != file_count={file_count}，请检查 chunks 文件是否被修改过"
        )
    INDEXES_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index,str(INDEX_FILE))

    meta = {
        "model_name": EMBED_MODEL_NAME,
        "dim": int(index.d),
        "count": int(index.ntotal),
        "chunks_sha256": _sha256_of_file(CHUNKS_FILE),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "metadata_path": str(CHUNKS_FILE),
        "meta_extra": meta_extra or {},
    }
    with open(INDEX_META_FILE,"w",encoding="utf-8") as f:
        json.dump(meta,f,ensure_ascii=False,indent=2)






def load_index()->tuple[faiss.Index, list[dict[str,Any]], dict[str,Any]]:
    
    if not INDEX_FILE.exists():
        raise FileNotFoundError(f"索引文件不存在：{INDEX_FILE}")
    if not INDEX_META_FILE.exists():
        raise FileNotFoundError(f"索引元数据文件不存在：{INDEX_META_FILE}")
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"chunks 文件不存在：{CHUNKS_FILE}")
    index = faiss.read_index(str(INDEX_FILE))
    with open(INDEX_META_FILE,"r",encoding="utf-8") as f:
        meta=json.load(f)
    chunks = _read_chunks()
    
    if meta["model_name"] != EMBED_MODEL_NAME :
        raise ValueError(f"模型名称不匹配：meta.model_name={meta['model_name']} vs EMBED_MODEL_NAME={EMBED_MODEL_NAME}")
    if meta["dim"] !=index.d:
        raise ValueError(f"索引维度不匹配：meta.dim={meta['dim']} vs index.d={index.d}")
    if meta["count"]!=index.ntotal:
        raise ValueError(f"索引数量不匹配：meta.count={meta['count']} vs index.ntotal={index.ntotal}")
    if index.ntotal != len(chunks):
        raise ValueError(f"索引数量不匹配：index.ntotal={index.ntotal} vs len(chunks)={len(chunks)}")
    if meta["chunks_sha256"]!=_sha256_of_file(CHUNKS_FILE):
        raise ValueError("索引元数据中的 chunks_sha256 与实际文件不匹配，可能 chunks 文件被修改过")
    return index,chunks,meta



def search(
        query_vector:np.ndarray,
        top_k:int=5,
)->list[dict[str,Any]]:
    if query_vector.ndim !=1:
        raise ValueError(f"query_vector 必须是 1-D，收到 shape={query_vector.shape}")
    if query_vector.shape[0] != EMBED_DIM:
        raise ValueError(f"query_vector 的维度必须是 {EMBED_DIM}，收到 {query_vector.shape[0]}")

    q =np.ascontiguousarray(query_vector.reshape(1,-1),dtype=np.float32)
    index,chunks,meta=load_index()

    k=min(top_k,index.ntotal)
    if k<= 0:
        return []
    scores,ids=index.search(q,k)
    scores=scores[0]
    ids =ids[0]

    hits: list[dict[str,Any]]=[]
    for row_idx,score in zip(ids,scores):
        if row_idx == -1:
            continue
        chunk =chunks[int(row_idx)]
        hits.append({
            "score": float(score),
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
        })
    return hits
