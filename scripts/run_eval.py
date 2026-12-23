from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    EVAL_QUESTIONS_FILE,
    EVAL_REPORT_FILE,
    EVAL_RESULTS_FILE,
)
from app.embed.embedder import embed_query
from app.generation.citation import (
    extract_citation_indices,
    resolve_citations,
    validate_citation_ids,
)
from app.generation.llm import chat
from app.generation.prompt import MAX_EVIDENCE_NUM, build_messages
from app.retrieval.vector_store import search

REFUSAL_HEAD_CHARS = 80
TOP_K=5
REFUSAL_MARKERS = (
    "无法回答",
    "无法根据",
    "无法从提供",
    "没有提供",
    "资料中没有",
    "未提及",
)
def load_questions() ->list[dict[str,Any]]:
    with EVAL_QUESTIONS_FILE.open(encoding="utf-8") as source :
        return [json.loads(line) for line in source if line.strip()]

def hit_matchse_gold(hit: dict[str,Any],gold:str) ->bool:
    if "#" in gold:
        file_name, anchor = gold.split("#", 1)
    else:
        file_name, anchor = gold, ""

    if hit.get("source") != file_name:
        return False
    if not anchor:
        return True
    if anchor.startswith("p") and anchor[1:].isdigit():
        page= int (anchor[1:])
        start = hit.get("page_start")
        end = hit.get("page_end")
        if start is None:
            return False
        if end is None:
            return start==page
        return start <= page <=end

    section = (hit.get("section") or "").strip()
    if not section:
        return False
    leaf = section.split(" > ")[-1].strip().strip("[]*").strip().lower()
    target = anchor.strip().strip("[]*").strip().lower()
    return leaf == target

def match_gold(
    hits:list[dict[str,Any]], 
    gold_sources: list[str],
) -> tuple[list[dict[str,Any]],list[str],int | None]:
    matched: list[dict[str,Any]] = []
    missed: list[str]= []
    best_rank: int | None =None 
    for gold in gold_sources:
        rank =None
        for index , hit in enumerate(hits,start=1):
            if hit_matchse_gold(hit,gold):
                rank = index
                break
        if rank is None:
            missed.append(gold)
        else:
            matched.append({"gold": gold , "rank": rank})
            if best_rank is None or rank < best_rank:
                best_rank = rank

    return matched, missed ,best_rank


def match_gold_chunks(
    hits: list[dict[str, Any]],
    gold_chunk_ids: list[str],
) -> tuple[list[dict[str, Any]], list[str], int | None]:
    matched: list[dict[str, Any]] = []
    missed: list[str] = []
    best_rank: int | None = None
    for gold_chunk_id in gold_chunk_ids:
        rank = None
        for index, hit in enumerate(hits, start=1):
            if hit["chunk_id"] == gold_chunk_id:
                rank = index
                break
        if rank is None:
            missed.append(gold_chunk_id)
        else:
            matched.append({"chunk_id": gold_chunk_id, "rank": rank})
            if best_rank is None or rank < best_rank:
                best_rank = rank
    return matched, missed, best_rank


def is_refusal(answer: str) -> bool:
    head = answer.strip()[:REFUSAL_HEAD_CHARS]
    return any(marker in head for marker in REFUSAL_MARKERS)

def evaluate_one(question:dict[str,Any]) -> dict[str,Any] :
    t0 = time.perf_counter()
    query_vec = embed_query(question["question"])
    hits =search(query_vec , top_k=TOP_K)
    t_retrieval = time.perf_counter()

    gold_sources=question.get("gold_sources", [])
    matched , missed ,best_rank = match_gold(hits , gold_sources)
    gold_chunk_ids = question.get("gold_chunk_ids", [])
    if question["type"] != "unanswerable" and not gold_chunk_ids:
        raise ValueError(f"{question['id']} 缺少 gold_chunk_ids")
    matched_chunks, missed_chunks, chunk_best_rank = match_gold_chunks(
        hits,
        gold_chunk_ids,
    )

    # 初始化结果字典，先填入检索相关字段
    result: dict[str, Any] = {
        "id": question["id"],
        "question": question["question"],
        "type": question["type"],
        "gold_sources": gold_sources,
        "gold_matched": matched,
        "gold_missed": missed,
        "gold_best_rank": best_rank,
        "gold_chunk_ids": gold_chunk_ids,
        "gold_chunk_matched": matched_chunks,
        "gold_chunk_missed": missed_chunks,
        "gold_chunk_best_rank": chunk_best_rank,
        # 有 chunk gold 时：是否至少命中一个 / 命中比例；无 gold 时为 None
        "chunk_hit_at_k": bool(matched_chunks) if gold_chunk_ids else None,
        "chunk_recall_at_k": round(
            len(matched_chunks) / len(gold_chunk_ids),
            4,
        )
        if gold_chunk_ids
        else None,
        # 检索耗时（毫秒）
        "retrieval_ms": round((t_retrieval - t0) * 1000, 1),
        # 记录 top-k 命中的精简信息，便于后续分析
        "top_k": [
            {
                "rank": rank,
                "chunk_id": hit["chunk_id"],
                "source": hit["source"],
                "title": hit["title"],
                "section": hit["section"],
                "page_start": hit["page_start"],
                "page_end": hit["page_end"],
                "score": round(hit["score"], 4),
            }
            for rank, hit in enumerate(hits, start=1)
        ],
        # 生成阶段相关字段先占位
        "answer": "",
        "cited_ids": [],
        "invalid_citation_ids": [],
        "resolved_citations": [],
        "is_refusal": False,
        "llm_error": None,
        "generation_ms": None,
    }

    try:
        messages = build_messages(question["question"] , hits)
        t_generation = time.perf_counter()
        answer = chat(messages)
        result["generation_ms"] = round((time.perf_counter() - t_generation) * 1000, 1)
    except Exception as exc:
        # LLM 调用异常：记录错误类型与信息，直接返回（后续字段保持占位值）
        result["llm_error"] = f"{type(exc).__name__}: {exc}"
        return result

    cited_ids =extract_citation_indices(answer)
    n_evidence = min(len(hits), MAX_EVIDENCE_NUM)
    valid_ids, invalid_ids = validate_citation_ids(cited_ids, n_hits=n_evidence)

    result["answer"] = answer
    result["cited_ids"] = cited_ids
    result["invalid_citation_ids"] = invalid_ids
    # 把合法编号解析为对应的 chunk 引用信息
    result["resolved_citations"] = resolve_citations(valid_ids, hits)
    # 判定回答是否属于拒答
    result["is_refusal"] = is_refusal(answer)
    return result

def summarize(results : list[dict[str,Any]]) -> dict[str,Any]:
    answerable = [r for r in results if r["type"] != "unanswerable"]
    unanswerable = [r for r in results if r["type"] == "unanswerable"]

    total_gold_chunks = sum(len(r["gold_chunk_ids"]) for r in answerable)
    matched_gold_chunks = sum(len(r["gold_chunk_matched"]) for r in answerable)
    mrr_values = [
        1.0 / r["gold_chunk_best_rank"]
        for r in answerable
        if r["gold_chunk_best_rank"]
    ]
    return {
        # 报告生成时间（UTC ISO 格式）
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(results),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        # HitRate@5：可回答问题中至少命中一个 gold chunk 的比例
        "hit_rate_at_5": round(
            sum(1 for r in answerable if r["chunk_hit_at_k"]) / len(answerable),
            4,
        )
        if answerable
        else 0.0,
        # Recall@5：每个可回答问题的 gold chunk 召回率取宏平均
        "recall_at_5": round(
            sum(r["chunk_recall_at_k"] for r in answerable) / len(answerable),
            4,
        )
        if answerable
        else 0.0,
        # Gold 覆盖率@5：全部 gold chunk 上的微平均召回率
        "gold_coverage_at_5": round(matched_gold_chunks / total_gold_chunks, 4)
        if total_gold_chunks
        else 0.0,
        # MRR@5：首个命中 gold chunk 的倒数排名，未命中按 0 计入
        "mrr_at_5": round(sum(mrr_values) / len(answerable), 4)
        if answerable
        else 0.0,
        # 可回答问题中却被拒答的 id 列表（漏答）
        "answerable_refused": [
            r["id"] for r in answerable if r["is_refusal"]
        ],
        # 不可回答问题的拒答准确率
        "unanswerable_refusal_accuracy": round(
            sum(1 for r in unanswerable if r["is_refusal"]) / len(unanswerable),
            4,
        )
        if unanswerable
        else 0.0,
        # 不可回答问题中未拒答且无 LLM 错误的 id 列表（幻觉）
        "hallucinated_on_unanswerable": [
            r["id"]
            for r in unanswerable
            if not r["is_refusal"] and not r["llm_error"]
        ],
        # 出现非法引用编号的问题 id 列表
        "invalid_citation_questions": [
            r["id"] for r in results if r["invalid_citation_ids"]
        ],
        # LLM 调用失败的问题 id 列表
        "llm_errors": [r["id"] for r in results if r["llm_error"]],
    }

def main() -> int:
    questions = load_questions()
    print(f"评测问题数：{len(questions)}\n")
    results : list[dict[str,Any]] = []
    for index , question in enumerate(questions,start=1):
        print(
            f"[{index}/{len(questions)}] "
            f"{question['id']} ({question['type']}) "
            f"{question['question']}"
        )
        result = evaluate_one(question)
        results.append(result)
        if result["llm_error"]:
            print(f"    LLM 失败: {result['llm_error']}")
            continue

        if result["gold_chunk_ids"]:
            if result["gold_chunk_best_rank"]:
                print(
                    f"    chunk 命中: best_rank={result['gold_chunk_best_rank']} "
                    f"recall@5={result['chunk_recall_at_k']} "
                    f"missed={result['gold_chunk_missed']}"
                )
            else:
                print(
                    f"    chunk 未命中: recall@5={result['chunk_recall_at_k']} "
                    f"missed={result['gold_chunk_missed']}"
                )
        
        print(
            f"    citations={result['cited_ids']} "
            f"invalid={result['invalid_citation_ids']} "
            f"refusal={result['is_refusal']}"
        )
    


    EVAL_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_RESULTS_FILE.open("w", encoding="utf-8") as output:
        for result in results:
            output.write(json.dumps(result, ensure_ascii=False) + "\n")

    summary = summarize(results)
    EVAL_REPORT_FILE.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n结果文件: {EVAL_RESULTS_FILE}")
    print(f"汇总报告: {EVAL_REPORT_FILE}\n")
    for key, value in summary.items():
        print(f"{key}: {value}")

    return 0

if __name__ == "__main__":
    # 以 main() 的返回值作为进程退出码
    raise SystemExit(main())
