from __future__ import annotations

from typing import Any

MAX_EVIDENCE_CHARS = 2000

MAX_EVIDENCE_NUM = 5

def _format_one(idx:int,hit : dict[str,Any] ) -> str:
    """把单条 hit 格式化成一段带编号的证据文本。"""
    source = hit.get("source") or "unknown"
    title = hit.get("title") or ""
    section = hit.get("section") or ""
    page_start = hit.get("page_start")
    page_end = hit.get("page_end")
    text = (hit.get("text") or "").strip()

    if len(text) > MAX_EVIDENCE_CHARS:
        text = text[:MAX_EVIDENCE_CHARS] + "..."

    if page_start is not None and page_end is not None and page_start != page_end:
        page_str = f"{page_start}-{page_end}"
    elif page_start is not None:
        page_str = str(page_start)
    else:
        page_str = ""

    meta_parts = [f"来源: {source}"]
    if title:
        meta_parts.append(f"标题: {title}")
    if section:
        meta_parts.append(f"章节: {section}")
    if page_str:
       meta_parts.append(f"页: {page_str}")
    meta_line = " | ".join(meta_parts)

    return f"[{idx}] {meta_line}\n{text}"

def build_evidence_block(hits: list[dict[str,Any]]) -> str:
    """把 hits 列表拼成一个整体证据块（供 system 或 user 消息使用）。"""
    if not hits:
        return "无相关证据"

    lines: list[str] = []
    for i,hit in enumerate(hits[: MAX_EVIDENCE_NUM] , start =1):
        lines.append(_format_one(i,hit))

    return "\n\n".join(lines)

# ------------------------- Prompt 模板 -------------------------
SYSTEM_PROMPT = """你是一个严谨的文档问答助手。你必须遵守以下规则：

1. 只能依据【证据】中的内容回答，不得使用证据之外的常识或臆测。
2. 如果证据不足以回答问题，直接回答："根据提供的资料无法回答该问题。"，不要编造。
3. 回答中引用证据时，必须使用方括号编号，例如 [1]、[2]，编号对应证据前的序号。
4. 一句话可以引用多条证据，写成 [1][3]。
5. 不要输出证据编号之外的引用（如 [6]），也不要用圆括号或"第X条"代替方括号编号。
6. 回答用中文，简洁准确。"""


def build_messages(
        question:str,
        hits:list[dict[str,Any]],

) -> list[dict[str,str]]:
    evidence = build_evidence_block(hits)
    if evidence:
        user_content = (
            "【证据】\n"
            f"{evidence}\n\n"
            "【问题】\n"
            f"{question}\n\n"
            "请依据上述证据回答，并标注引用编号。"
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]