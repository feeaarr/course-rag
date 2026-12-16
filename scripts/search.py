from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embed.embedder import embed_query
from app.retrieval.vector_store import search

def _fmt_page(hit:dict) -> str:
    ps , pe =hit.get("page_start"), hit.get("page_end")
    if ps is None and pe is None:
        return "-"
    if ps == pe or pe is None:
        return str(ps)
    return f"{ps}-{pe}"

def _short(text:str | None, n : int =160) -> str:
    if not text:
        return ""
    text = text.replace("\n","").strip()
    if len(text) <=n:
        return text
    return text[:n] + "..."

def main() -> None:
    parser = argparse.ArgumentParser(description="在向量索引中搜索查询文本")
    parser.add_argument("query", type=str, help="查询文本")
    parser.add_argument("--top_k", type=int, default=5, help="返回的最相似结果数量")
    args = parser.parse_args()

    query = args.query.strip()
    if not query:
        print("查询文本不能为空")
        sys.exit(1)

    print(f"查询文本: {query}")
    qvec =embed_query(query)
    print  (f"向量化完成，shape={qvec.shape}")

    print(f"开始在索引中搜索 top_k={args.top_k} ...")
    hits = search(qvec,top_k=args.top_k)
    print(f"搜索完成，找到 {len(hits)} 个结果\n")

    if not hits:
        print("没有找到匹配的结果")
        return

    print(f"[3/3] 命中 {len(hits)} 条\n")
    for rank, hit in enumerate(hits, 1):
        print("=" * 70)
        print(f"#{rank}  score={hit['score']:.4f}")
        print(f"     chunk_id : {hit.get('chunk_id')}")
        print(f"     source   : {hit.get('source')}")
        print(f"     title    : {hit.get('title')}")
        print(f"     section  : {hit.get('section')}")
        print(f"     page     : {_fmt_page(hit)}")
        print(f"     text     : {_short(hit.get('text'))}")
    print("=" * 70)


if __name__ == "__main__":
    main()