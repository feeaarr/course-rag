import json
import sys
from collections import Counter
from pathlib import Path
from markdown_it import MarkdownIt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf
from app.config import DOCS_DIR, INGESTED_FILE, SUPPORTED_SUFFIXES
MARKDOWN = MarkdownIt("commonmark")

def discover_documents(docs_dir: Path) -> list[Path]:
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"文档目录不存在: {docs_dir}")

    return sorted(
        path
        for path in docs_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def load_pdf(path: Path) -> tuple[list[dict], int, list[int]]:
    result=[]
    blank_pages = []


    with pymupdf.open(path) as doc:

        total_pages = doc.page_count

        for page_num,page in enumerate(doc):
            text =page.get_text("text")
            if not text.strip():
                blank_pages.append(page_num + 1)
                continue
            result.append({
            "doc_id":path.stem,
            "source":path.name,
            "page":page_num + 1,
            "section":None,
            "text":text,
        })

    return result, total_pages, blank_pages




def _heading_text(inline) -> str:
    if inline is None:
        return ""

    if inline.children:
        return "".join(
            child.content
            for child in inline.children
            if child.type in {"text", "code_inline"}
        ).strip()

    return inline.content.strip()


def _markdown_headings(raw_text: str):
    tokens = MARKDOWN.parse(raw_text)
    lines = raw_text.splitlines()

    headings = []
    hierarchy = []

    for index, token in enumerate(tokens):
        if token.type != "heading_open" or not token.map:
            continue

        inline = next(
            (
                candidate
                for candidate in tokens[index + 1 : index + 4]
                if candidate.type == "inline"
            ),
            None,
        )
        title = _heading_text(inline)
        if not title:
            continue

        level = int(token.tag[1])

        while hierarchy and hierarchy[-1][0] >= level:
            hierarchy.pop()

        hierarchy.append((level, title))

        headings.append(
            {
                "line": token.map[0],
                "section": " > ".join(text for _, text in hierarchy),
            }
        )

    return headings, lines

def load_md(path: Path) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8-sig")

    if not raw_text.strip():
        return []

    headings, lines = _markdown_headings(raw_text)

    if not headings:
        return [
            {
                "doc_id": path.stem,
                "source": path.name,
                "page": None,
                "section": "Full document",
                "text": raw_text.strip(),
            }
        ]

    result = []

    preamble = "\n".join(lines[: headings[0]["line"]]).strip()
    if preamble:
        result.append(
            {
                "doc_id": path.stem,
                "source": path.name,
                "page": None,
                "section": "Preamble",
                "text": preamble,
            }
        )

    for index, heading in enumerate(headings):
        start = heading["line"]
        end = (
            headings[index + 1]["line"]
            if index + 1 < len(headings)
            else len(lines)
        )
        text = "\n".join(lines[start:end]).strip()

        if not text:
            continue

        result.append(
            {
                "doc_id": path.stem,
                "source": path.name,
                "page": None,
                "section": heading["section"],
                "text": text,
            }
        )

    return result


def ingest():
    files = discover_documents(DOCS_DIR)
    print(f"文档目录: {DOCS_DIR}")
    print(f"发现 {len(files)} 个待处理文件\n")

    all_docs=[]
    for path in files:
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            records, total_pages, blank_pages = load_pdf(path)
        elif suffix in {".md", ".markdown"}:
            records = load_md(path)
            total_pages = None
            blank_pages = []
        else:
            print(f"跳过不支持的文件类型: {path.name}")
            continue
        
        chars = sum(len(record["text"]) for record in records)

        if total_pages is None:
            print(
                f"OK {path.name} | "
                f"records={len(records)} | "
                f"chars={chars}"
            )
        else:
            print(
                f"OK {path.name} | "
                f"pages={total_pages} | "
                f"records={len(records)} | "
                f"blank={len(blank_pages)} | "
                f"chars={chars}"
            )
        all_docs.extend(records)


    INGESTED_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INGESTED_FILE.open("w", encoding="utf-8") as output:
        for record in all_docs:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n共写入 {len(all_docs)} 条记录")
    print(f"输出文件: {INGESTED_FILE}")

    counts = Counter(record["doc_id"] for record in all_docs)
    for doc_id, count in counts.items():
        print(f"  {doc_id}: {count} 条")



    
if __name__=="__main__":
    ingest()
