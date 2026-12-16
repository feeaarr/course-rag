from __future__ import annotations
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.embed.embedder import embed_query
from app.retrieval.vector_store import search

from app.generation.prompt import build_messages          # noqa: E402
from app.generation.llm import chat                        # noqa: E402
from app.generation.citation import (                      # noqa: E402
    extract_citation_indices,
    validate_citation_ids,
    resolve_citations,
    format_citation_footer,
)
TOP_K=5

def answer_once(question:str) -> None:
    question = question.strip()
    if not question:
        return
    print(f"\n问题:{question}")
    query_vec =embed_query(question)
    hits = search(query_vec,top_k=TOP_K)
    if not hits:
        print("（未检索到证据）")
        print("回答：根据提供的资料无法回答该问题。")
        print("参考来源：（无）")
        return

    messages = build_messages(question, hits)
    try:
        answer =chat(messages)
    except Exception as e:
        print(f"[LLM 调用失败] {type(e).__name__}: {e}")
        return
    ids =extract_citation_indices(answer)
    valid_ids,invalid_ids = validate_citation_ids(ids,n_hits=len(hits))

    resolved =resolve_citations(valid_ids,hits)
    print(f"\n回答：{answer}\n")
    if invalid_ids:
        print(f"⚠ 检测到越界引用编号（已忽略）：{invalid_ids}")
    print(format_citation_footer(resolved))

def main() -> None:
    if len(sys.argv) > 1:
        answer_once(" ".join(sys.argv[1:]))
        return 
    print("交互模式：输入问题回车；输入 exit 退出。")

    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if line.lower() in {"exit", "quit"}:
            print("再见。")
            break
        answer_once(line)

if __name__=="__main__":
    main()