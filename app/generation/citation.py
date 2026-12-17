from __future__ import annotations

import re
from typing import Any

CITATION_RE = re.compile(r"\[(\d+)\]")
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")

def extract_citation_indices(answer: str)->list[int]:
    """从回答文本中提取引用编号，去重且保持首次出现顺序。

    示例：
        "出差住宿标准见 [1]，报销流程见 [2][1]。"
        -> [1, 2]
    """

    if not answer:
        return []

    # 代码片段里的 [0] 是数组下标，不是引用编号
    text = _FENCED_CODE_RE.sub(" ", answer)
    text = _INLINE_CODE_RE.sub(" ", text)

    seen:set[int] =set()
    ordered: list[int] = []
    for m in CITATION_RE.finditer(text):
        num = int(m.group(1))
        if num not in seen:
            seen.add(num)
            ordered.append(num)
    return ordered

def validate_citation_ids(ids:list[int],n_hits: int,) -> tuple[list[int],list[int]]:
    """验证引用编号是否在有效范围内，返回合法编号和非法编号列表。

    参数:
        ids: 引用编号列表
        n_hits: 有效的最大编号（即 hits 列表长度）

    返回:
        (valid_ids, invalid_ids)
    """
    valid : list[int] =[]
    invalid : list[int] = []
    for i in ids:
        if 1 <=i <= n_hits:
            valid.append(i)
        else:
            invalid.append(i)
    return valid,invalid

def resolve_citations(
        ids: list[int],
        hits: list[dict[str,Any]],
)-> list[dict[str,Any]]:
    result: list[dict[str,Any]] = []
    for i in ids:
        if not (1<=i<=len(hits)):
            continue
        hit =hits[i-1]
        page = ""
        ps , pe =hit.get("page_start") , hit.get("page_end")
        if ps is not None and pe is not None and ps != pe:
            page = f"{ps}-{pe}"
        elif ps is not None:
            page = str(ps)
        result.append({
            "id": i,
            "source": hit.get("source") or "unknown",
            "title": hit.get("title") or "",
            "section": hit.get("section") or "",
            "page": page,
            # 保留 chunk_id 方便调试 / 前端跳转
            "chunk_id": hit.get("chunk_id"),
            "doc_id": hit.get("doc_id"),
        })
    return result

def format_citation_footer(
        resolved: list[dict[str,Any]],
) -> str:
    if not resolved:
        return "参考来源：（无）"
    lines=["参考来源："]
    for r in resolved:
        parts = [f"[{r['id']}]", r["source"]]
        if r["title"]:
            parts.append(r["title"])
        if r["section"]:
            parts.append(r["section"])
        if r["page"]:
            parts.append(f"页 {r['page']}")
        lines.append("  " + " | ".join(parts))
    return "\n".join(lines)