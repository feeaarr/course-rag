import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf

from app.config import (
    DOCS_DIR,
    INGEST_REPORT_FILE,
    INGESTED_FILE,
    MANIFEST_FILE,
    SUPPORTED_SUFFIXES,
)

MARKDOWN = MarkdownIt("commonmark")
REQUIRED_MANIFEST_FIELDS = {
    "doc_id",
    "file_name",
    "format",
    "title",
    "origin_url",
    "license_note",
    "sha256",
    "expected_page_count",
}


def discover_documents(docs_dir: Path) -> list[Path]:
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"文档目录不存在: {docs_dir}")

    return sorted(
        path
        for path in docs_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def load_manifest(path: Path = MANIFEST_FILE) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"语料清单不存在: {path}")

    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            line = line.strip()
            if not line:
                continue

            item = json.loads(line)
            missing = REQUIRED_MANIFEST_FIELDS - set(item)
            if missing:
                raise ValueError(
                    f"{path.name}:{line_number} 缺少字段: "
                    f"{', '.join(sorted(missing))}"
                )
            if item["format"] not in {"pdf", "md"}:
                raise ValueError(
                    f"{path.name}:{line_number} format 必须是 pdf 或 md"
                )
            items.append(item)

    doc_ids = [item["doc_id"] for item in items]
    duplicates = sorted(
        doc_id for doc_id, count in Counter(doc_ids).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"语料清单存在重复 doc_id: {', '.join(duplicates)}")
    if not items:
        raise ValueError(f"语料清单为空: {path}")
    return items


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_file_set(
    manifest: list[dict[str, Any]],
    files: list[Path],
    docs_dir: Path,
) -> dict[str, dict[str, Any]]:
    manifest_by_id = {item["doc_id"]: item for item in manifest}
    files_by_id = {path.stem: path for path in files}

    missing = sorted(set(manifest_by_id) - set(files_by_id))
    extra = sorted(set(files_by_id) - set(manifest_by_id))
    if missing or extra:
        details = []
        if missing:
            details.append(f"缺失文件: {', '.join(missing)}")
        if extra:
            details.append(f"未登记文件: {', '.join(extra)}")
        raise ValueError(
            f"{docs_dir} 与语料清单不一致；" + "；".join(details)
        )

    return manifest_by_id


def load_pdf(path: Path) -> tuple[list[dict[str, Any]], int, list[int]]:
    result: list[dict[str, Any]] = []
    blank_pages: list[int] = []

    with pymupdf.open(path) as document:
        total_pages = document.page_count

        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text")
            if not text.strip():
                blank_pages.append(page_number)
                continue

            result.append(
                {
                    "doc_id": path.stem,
                    "source": path.name,
                    "page": page_number,
                    "section": None,
                    "text": text,
                }
            )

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


def _markdown_headings(
    raw_text: str,
) -> tuple[list[dict[str, int | str]], list[str]]:
    tokens = MARKDOWN.parse(raw_text)
    lines = raw_text.splitlines()
    headings: list[dict[str, int | str]] = []
    hierarchy: list[tuple[int, str]] = []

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


def load_md(path: Path) -> list[dict[str, Any]]:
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

    result: list[dict[str, Any]] = []
    preamble = "\n".join(lines[: int(headings[0]["line"])]).strip()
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
        start = int(heading["line"])
        end = (
            int(headings[index + 1]["line"])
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
                "section": str(heading["section"]),
                "text": text,
            }
        )

    return result


def attach_metadata(
    records: list[dict[str, Any]],
    manifest_item: dict[str, Any],
) -> list[dict[str, Any]]:
    title = manifest_item["title"].strip()
    if not title:
        raise ValueError(f"{manifest_item['doc_id']} 的 title 为空")

    doc_id = manifest_item["doc_id"]
    document_format = manifest_item["format"]
    result: list[dict[str, Any]] = []

    for index, record in enumerate(records, start=1):
        if document_format == "pdf":
            page = record["page"]
            if not isinstance(page, int) or page < 1:
                raise ValueError(f"{doc_id} 存在非法页码: {page!r}")
            block_id = f"{doc_id}:p{page:03d}"
        else:
            if record["page"] is not None:
                raise ValueError(f"{doc_id} 的 Markdown 记录页码应为 None")
            block_id = f"{doc_id}:s{index:03d}"

        result.append(
            {
                "block_id": block_id,
                "doc_id": doc_id,
                "source": record["source"],
                "page": record["page"],
                "title": title,
                "section": record["section"],
                "text": record["text"],
            }
        )

    return result


def ingest() -> int:
    files = discover_documents(DOCS_DIR)
    manifest = load_manifest(MANIFEST_FILE)
    manifest_by_id = validate_file_set(manifest, files, DOCS_DIR)

    print(f"文档目录: {DOCS_DIR}")
    print(f"语料清单: {MANIFEST_FILE}")
    print(f"发现 {len(files)} 个待处理文件\n")

    all_records: list[dict[str, Any]] = []
    report_documents: list[dict[str, Any]] = []

    for path in files:
        item = manifest_by_id[path.stem]
        suffix = path.suffix.lower()
        expected_format = "pdf" if suffix == ".pdf" else "md"

        if item["file_name"] != path.name:
            raise ValueError(
                f"{path.stem} 的文件名与语料清单不一致: "
                f"{item['file_name']} != {path.name}"
            )
        if item["format"] != expected_format:
            raise ValueError(
                f"{path.stem} 的格式与语料清单不一致: "
                f"{item['format']} != {expected_format}"
            )

        actual_sha256 = sha256_file(path)
        if actual_sha256 != item["sha256"]:
            raise ValueError(
                f"{path.name} 的 SHA256 与语料清单不一致；"
                "文件可能已被修改或替换"
            )

        if expected_format == "pdf":
            records, total_pages, blank_pages = load_pdf(path)
            if item["expected_page_count"] != total_pages:
                raise ValueError(
                    f"{path.name} 页数与语料清单不一致: "
                    f"{item['expected_page_count']} != {total_pages}"
                )
        else:
            records = load_md(path)
            total_pages = None
            blank_pages = []

        records = attach_metadata(records, item)
        chars = sum(len(record["text"]) for record in records)

        if total_pages is None:
            print(
                f"OK {path.name} | "
                f"blocks={len(records)} | chars={chars}"
            )
        else:
            print(
                f"OK {path.name} | "
                f"pages={total_pages} | "
                f"blocks={len(records)} | "
                f"blank={len(blank_pages)} | "
                f"chars={chars}"
            )

        all_records.extend(records)
        report_documents.append(
            {
                "doc_id": item["doc_id"],
                "file_name": path.name,
                "format": expected_format,
                "title": item["title"],
                "sha256": item["sha256"],
                "expected_page_count": item["expected_page_count"],
                "total_pages": total_pages,
                "blocks": len(records),
                "blank_pages": blank_pages,
                "chars": chars,
                "status": "ok",
            }
        )

    INGESTED_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INGESTED_FILE.open("w", encoding="utf-8") as output:
        for record in all_records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    pdf_blocks = sum(
        record["source"].endswith(".pdf") for record in all_records
    )
    markdown_blocks = len(all_records) - pdf_blocks
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_file": str(MANIFEST_FILE.relative_to(PROJECT_ROOT)),
        "total_documents": len(files),
        "total_blocks": len(all_records),
        "pdf_blocks": pdf_blocks,
        "markdown_blocks": markdown_blocks,
        "documents": report_documents,
    }
    INGEST_REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n共写入 {len(all_records)} 个文本块")
    print(f"输出文件: {INGESTED_FILE}")
    print(f"入库报告: {INGEST_REPORT_FILE}")

    counts = Counter(record["doc_id"] for record in all_records)
    for doc_id, count in counts.items():
        print(f"  {doc_id}: {count} 块")

    return 0


if __name__ == "__main__":
    raise SystemExit(ingest())
