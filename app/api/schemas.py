from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

class QueryRequest(BaseModel):
    question : str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=5)

    @field_validator("question")
    @classmethod

    def question_not_blank(cla,value:str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question 不能为空")
        return value

class Citation(BaseModel):
    """单条引用（证据来源）模型。

    对应 answer_question 返回的 citations 列表中的每一项。
    """
    id: int                          # 引用编号（从 1 开始，对应回答中的 [1]、[2]）
    source: str                      # 来源文件/路径
    title: str = ""                  # 文档标题，默认空字符串
    section: str = ""                # 章节，默认空字符串
    page: str = ""                   # 页码，默认空字符串
    score: float | None = None       # 检索相似度分数，可能为空
    chunk_id: str | None = None      # 文本块 ID，可能为空
    doc_id: str | None = None        # 文档 ID，可能为空

class QueryResponse(BaseModel):
    """问答接口的响应体模型。

    对应 answer_question 的返回值结构。
    """
    answer: str                      # LLM 生成的回答文本
    citations: list[Citation]        # 引用列表
    latency_ms: float                # 整体处理耗时（毫秒）
    refused: bool                    # 是否判定为拒答
    invalid_citation_ids: list[int]  # 回答中出现的无效引用编号

class HealthResponse(BaseModel):
    """健康检查接口的响应体模型。"""
    status: str                      # 服务状态，如 "ok"
    index_ready: bool                # 索引是否已就绪
    chunks: int                      # 当前分块数量
    index_count: int | None = None   # 索引中的向量条数，未就绪时可能为空

class UploadResponse(BaseModel):
    """文档上传接口的响应体模型。"""
    doc_id: str                      # 文档唯一 ID
    file_name: str                   # 上传的原始文件名
    format: str                      # 文件格式（如 pdf、md）
    sha256: str                      # 文件内容的 SHA-256 校验值
    pages: int | None = None         # 页数，部分格式可能没有页码概念，故可为空

class IndexBuildResponse(BaseModel):
    """重建索引接口的响应体模型。

    对应 rebuild_index 的返回值结构。
    """
    documents: int                   # 文档总数
    blocks: int                      # 摄入后的块数（ingested 文件非空行数）
    chunks: int                      # 切分后的 chunk 总数
    index_count: int                 # 索引中实际向量条数
    index_dim: int                   # 向量维度