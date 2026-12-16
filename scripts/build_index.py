from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import CHUNKS_FILE, EMBED_DIM, EMBED_MODEL_NAME, INDEX_FILE, INDEX_META_FILE
from app.embed.embedder import embed_documents
from app.retrieval.vector_store import build_index, save_index, _read_chunks, _count_chunks

def main() -> None:
    if not CHUNKS_FILE.exists():
        print(f"未找到切分后的 chunks 文件: {CHUNKS_FILE}")
        sys.exit(1)

    chunks = _read_chunks()
    n = len(chunks)
    print(f"共读取到 {n} 个 chunks")

    if n==0:
        print("没有 chunks 可供建索引，退出")
        sys.exit(1)

    texts = [chunk["text"] for chunk in chunks]
    print(f"开始对 {n} 个 chunks 进行向量化...")
    vectors = embed_documents(texts)
    print(f"向量化完成，shape={vectors.shape}")

    if vectors.shape!=(n,EMBED_DIM):
        print(f"向量化结果的 shape 不符合预期: {vectors.shape}，退出")
        sys.exit(1)

    print("开始构建 FAISS 索引...")
    index = build_index(vectors)
    print("索引构建完成")

    print(f"保存索引到 {INDEX_FILE} ...")
    save_index(index) #这里应该怎么样

    print("[5/5] 完成")
    print("      " + "-" * 50)
    print(f"      模型      : {EMBED_MODEL_NAME}")
    print(f"      维度      : {index.d}")
    print(f"      条数      : {index.ntotal}")
    print(f"      chunks    : {CHUNKS_FILE}")
    print(f"      索引      : {INDEX_FILE}")
    print(f"      元数据    : {INDEX_META_FILE}")
    print("      " + "-" * 50)

if __name__ == "__main__":
    main()