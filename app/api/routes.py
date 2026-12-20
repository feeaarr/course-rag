from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pymupdf
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.api.schemas import (
    HealthResponse,
    IndexBuildResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)

from app.config import (
    CHUNKS_FILE,           # 分块文件 chunks.jsonl
    DOCS_DIR,              # 上传文档存放目录
    INDEX_FILE,            # 向量索引文件
    INDEX_META_FILE,       # 索引元数据文件
    MANIFEST_FILE,         # 文档清单 manifest.jsonl
    SUPPORTED_SUFFIXES,    # 支持上传的文件后缀集合
)

# 导入问答服务入口
from app.generation.service import answer_question
# 导入重建索引入口
from app.ingest.pipeline import rebuild_index

router =APIRouter()

def _read_manifest() -> list[dict[str,Any]]:
    if not MANIFEST_FILE.exists():
        return []
    with MANIFEST_FILE.open(encoding="utf-8") as source :
        return [json.loads(line) for line in source if line.strip()]

def _sha256(path:Path) -> str:
    digest =hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()

def _markdown_title(path:Path) ->str:
    text =path.read_text(encoding = "utf-8-sig")
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            if title:
                return title
    return path.stem

@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    index_ready=(
        INDEX_FILE.exists()
        and INDEX_META_FILE.exists()
        and CHUNKS_FILE.exists()
    )
    chunks = 0
    if CHUNKS_FILE.exists():
        with CHUNKS_FILE.open(encoding="utf-8") as source:
            chunks = sum(1 for line in source if line.strip())

    index_count: int | None =None 
    if INDEX_META_FILE.exists():
        meta = json.loads(INDEX_META_FILE.read_text(encoding="utf-8"))
        index_count = int(meta["count"])

    return HealthResponse(
        status="ok",
        index_ready=index_ready,
        chunks = chunks,
        index_count = index_count,
    )

@router.post("/query", response_model=QueryResponse)
def query(request:QueryRequest) -> QueryResponse:
    result = answer_question(request.question,request.top_k)
    return QueryResponse(**result)

@router.post("/documents/upload",response_model=UploadResponse)
async def upload_document(file:UploadFile=File(...)) ->UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    original_name = Path(
        file.filename.replace("\\","/")
    ).name
    if not original_name:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    suffix=Path(original_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {suffix or '<none>'}",
        )

    doc_id = Path(original_name).stem
    manifest = _read_manifest()

    if any(item.get("doc_id") == doc_id for item in manifest):
        raise HTTPException(
            status_code=409,
            detail=f"doc_id 已存在: {doc_id}",
        )

    DOCS_DIR.mkdir(parents=True , exist_ok=True)
    target = DOCS_DIR / original_name

    if target.exists():
        raise HTTPException(
            status_code=409,
            detail=f"文件已存在: {original_name}",
        )

    with target.open("wb") as output:
        while True:
            block = await file.read(1024*1024)
            if not block:
                break
            output.write(block)
    sha256=_sha256(target)
    if suffix ==".pdf":
        with pymupdf.open(target) as document:
            pages: int | None = document.page_count
        fmt ="pdf"
        title = doc_id
    else:
        pages=None
        fmt="md"
        title=_markdown_title(target)

    item = {
        "doc_id": doc_id,
        "file_name": original_name,
        "format": fmt,
        "title": title,
        "origin_url": "",                 # 上传来源 URL，留空
        "license_note": "uploaded via api",
        "sha256": sha256,
        "expected_page_count": pages,
    }
    manifest.append(item)
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_FILE.open("w", encoding="utf-8") as output:
        for row in manifest:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    return UploadResponse(
        doc_id=doc_id,
        file_name=original_name,
        format=fmt,
        sha256=sha256,
        pages=pages,
    )

@router.post("/index/build", response_model=IndexBuildResponse)
def build_index_endpoint() -> IndexBuildResponse:
    stats =rebuild_index()
    return IndexBuildResponse(**stats)