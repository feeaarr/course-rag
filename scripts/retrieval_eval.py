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

from app.config import EMBED_MODEL_NAME, EVAL_DIR, EVAL_QUESTIONS_FILE
from app.embed.embedder import embed_query
from app.retrieval.bm25_store import search_bm25
from app.retrieval.hybrid import rrf_fuse
from app.retrieval.vector_store import search as vector_search

CANDIDATE_K = 20
FINAL_K =5 
RRF_K = 60
RETRIEVAL_REPORT_FILE = EVAL_DIR / "retrieval_report.json"

def load_questions() -> list[dict[str, Any]]:
    with EVAL_QUESTIONS_FILE.open(encoding = "utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]

def _metric_at(
        hits: list[dict[str,Any]],
        gold_chunk_ids: list[str],
        k: int,
) ->dict[str,Any]:
    rank_by_id = {
        hit["chunk_id"] : rank
        for rank,hit in enumerate(hits[:k], start=1)
    }
    matched = sum(1 for chunk_id in gold_chunk_ids if chunk_id in rank_by_id)

    best_rank = min(
        (
            rank_by_id[chunk_id]
            for chunk_id in gold_chunk_ids
            if chunk_id in rank_by_id
        ),
        default=None,
    )

    return{
        "matched":matched,
        "recall" : round(matched / len(gold_chunk_ids), 4)
        if gold_chunk_ids
        else None,
        "reciprocal_rank" :round(1.0 / best_rank, 4) if best_rank else 0.0

    }

def _gold_ranks(
        hits: list[dict[str,Any]],
        gold_chunk_ids: list[str],
) -> dict[str, int | None]:
    rank_by_id = {
        hit["chunk_id"]: rank
        for rank, hit in enumerate(hits, start=1)
    }
    return {
        chunk_id : rank_by_id.get(chunk_id)
        for chunk_id in gold_chunk_ids
    }

def _compact_hits(hits: list[dict[str,Any]]) -> list[dict[str,Any]]:
    compact: list[dict[str,Any]] = []
    for rank , hit in enumerate(hits , start=1):
        item:dict [str,Any] ={
            "rank": rank,
            "chunk_id": hit["chunk_id"],
            "score" : round(float(hit["score"]) , 4)
        }
        for key in (
            "vector_rank",
            "vector_score",
            "bm25_rank",
            "bm25_score",
        ):
            if key in hit:
                value = hit[key]
                item[key]=(
                    round(float(value),4)
                    if key.endswith("_score") and value is not None
                    else value
                )
        compact.append(item)
    return compact

def _method_result(
        hits:list[dict[str,Any]],
        gold_chunk_ids: list[str],
        latency_ms:float,
) -> dict[str,Any]:
    return {
        "latency_ms": latency_ms,
        "at_5": _metric_at(hits, gold_chunk_ids, FINAL_K),
        "at_20": _metric_at(hits, gold_chunk_ids, CANDIDATE_K),
        "gold_ranks": _gold_ranks(hits[:CANDIDATE_K], gold_chunk_ids),
        "top_20": _compact_hits(hits[:CANDIDATE_K]),
    }

def evaluate_one(question:dict[str,Any]) ->dict[str,Any]:
    query =question["question"]
    gold_chunk_ids = question["gold_chunk_ids"]

    started = time.perf_counter()
    query_vector = embed_query(query)
    vector_hits = vector_search(query_vector, top_k=CANDIDATE_K)
    vector_ms = round((time.perf_counter() - started) * 1000, 1)

    started = time.perf_counter()
    bm25_hits= search_bm25(query,top_k = CANDIDATE_K)
    bm25_ms = round((time.perf_counter() - started) * 1000, 1)

    started = time.perf_counter()
    hybrid_hits = rrf_fuse(
        vector_hits=vector_hits,
        bm25_hits=bm25_hits,
        k=RRF_K,
        top_k=CANDIDATE_K,
    )
    fusion_ms=round((time.perf_counter()-started)*1000,1)
    hybrid_ms=round(vector_ms + bm25_ms +fusion_ms,1)

    return {
        "id": question["id"],
        "question": query,
        "type": question["type"],
        "gold_chunk_ids": gold_chunk_ids,
        "methods": {
            "vector": _method_result(vector_hits, gold_chunk_ids, vector_ms),
            "bm25": _method_result(bm25_hits, gold_chunk_ids, bm25_ms),
            "hybrid": _method_result(hybrid_hits, gold_chunk_ids, hybrid_ms),
        },
    }

def _summarize_method(
        records:list[dict[str,Any]],
        method:str,
) ->dict[str,Any]:
    total_questions = len(records)
    total_gold = sum(len(record["gold_chunk_ids"]) for record in records)
    summary:dict[str,Any] = {}

    for k in (FINAL_K,CANDIDATE_K):
        key=f"at_{k}"
        values = [record["methods"][method][key] for record in records]
        matched = sum(value["matched"] for value in values)

        summary[f"hit_rate_at_{k}"] = round(
            sum(1 for value in values if value["matched"] > 0)/total_questions,
            4,
        )

        # 召回率：逐题 recall 取平均
        summary[f"recall_at_{k}"] = round(
            sum(value["recall"] for value in values) / total_questions,
            4,
        )
        # gold 覆盖率：全部 gold 中被命中的比例（按 gold 加权）
        summary[f"gold_coverage_at_{k}"] = round(matched / total_gold, 4)
        # MRR：逐题 reciprocal_rank 取平均
        summary[f"mrr_at_{k}"] = round(
            sum(value["reciprocal_rank"] for value in values) / total_questions,
            4,
        )

    latencies=[
        record["methods"][method]["latency_ms"]
        for record in records
    ]
    summary["avg_retrieval_ms"] = round(
        sum(latencies) / len(latencies),
        1,
    )
    return summary

def summarize(records:list[dict[str,Any]]) ->dict[str,Any]:
    method_names = ("vector","bm25","hybrid")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),  # UTC 时间戳
        "total_questions": len(records),
        "candidate_k": CANDIDATE_K,
        "final_k": FINAL_K,
        "rrf_k": RRF_K,
        "embedding_model": EMBED_MODEL_NAME,   # 记录用的 embedding 模型，便于追溯
        "methods": {
            method: _summarize_method(records, method)
            for method in method_names
        },
    }


def main()->int:
    questions = [
        question
        for question in load_questions()
        if question["type"] != "unanswerable"
    ]
    print(f"检索评测问题数：{len(questions)}\n")

    embed_query("warmup")
    search_bm25("多头注意力预热",top_k=1)

    records: list[dict[str,Any]] = []
    for index, question in enumerate(questions,start=1):
        print(
            f"[{index}/{len(questions)}]"
            f"{question['id']}{question['question']}"
        )

        record=evaluate_one(question)

        records.append(record)

        for method in ("vector","bm25","hybrid"):
            result = record["methods"][method]
            print(
                f"    {method:<6} "
                f"recall@5={result['at_5']['recall']} "
                f"mrr@5={result['at_5']['reciprocal_rank']} "
                f"gold_ranks={result['gold_ranks']}"
            )

    summary = summarize(records)
    report={
        **summary,
        "questions": records
        }

    RETRIEVAL_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    RETRIEVAL_REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )



    # 打印报告路径与汇总指标
    print(f"\n检索报告: {RETRIEVAL_REPORT_FILE}\n")
    for method, metrics in summary["methods"].items():
        print(f"{method}:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
