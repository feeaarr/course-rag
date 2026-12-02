import importlib.util
import json
from pathlib import Path

import pymupdf
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INGEST_MODULE_PATH = PROJECT_ROOT / "scripts" / "ingest.py"


def _load_ingest_module():
    spec = importlib.util.spec_from_file_location(
        "course_rag_ingest",
        INGEST_MODULE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_markdown_parsing_preserves_sections_and_ignores_code_comments(
    tmp_path: Path,
) -> None:
    module = _load_ingest_module()
    path = tmp_path / "sample.md"
    path.write_text(
        "# Sample Document\n\n"
        "Intro.\n\n"
        "## Section One\n\n"
        "```python\n"
        "# This is a code comment, not a heading\n"
        "print('hello')\n"
        "```\n",
        encoding="utf-8",
    )

    records = module.load_md(path)
    sections = [record["section"] for record in records]

    assert sections == [
        "Sample Document",
        "Sample Document > Section One",
    ]
    assert all(record["page"] is None for record in records)
    assert not any("code comment" in section for section in sections)


def test_pdf_parsing_preserves_real_page_numbers_and_blank_pages(
    tmp_path: Path,
) -> None:
    module = _load_ingest_module()
    path = tmp_path / "sample.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Page one")
    document.new_page()
    document.save(path)
    document.close()

    records, total_pages, blank_pages = module.load_pdf(path)

    assert total_pages == 2
    assert blank_pages == [2]
    assert len(records) == 1
    assert records[0]["page"] == 1


def test_attach_metadata_adds_title_and_stable_block_ids(
    tmp_path: Path,
) -> None:
    module = _load_ingest_module()
    records = [
        {
            "doc_id": "sample",
            "source": "sample.md",
            "page": None,
            "section": "Sample",
            "text": "Body",
        }
    ]
    item = {
        "doc_id": "sample",
        "format": "md",
        "title": "Sample Document",
    }

    result = module.attach_metadata(records, item)

    assert result == [
        {
            "block_id": "sample:s001",
            "doc_id": "sample",
            "source": "sample.md",
            "page": None,
            "title": "Sample Document",
            "section": "Sample",
            "text": "Body",
        }
    ]


def test_load_manifest_rejects_duplicate_doc_ids(tmp_path: Path) -> None:
    module = _load_ingest_module()
    path = tmp_path / "manifest.jsonl"
    item = {
        "doc_id": "sample",
        "file_name": "sample.md",
        "format": "md",
        "title": "Sample",
        "origin_url": "https://example.com/sample",
        "license_note": "Test only",
        "sha256": "0" * 64,
        "expected_page_count": None,
    }
    path.write_text(
        json.dumps(item) + "\n" + json.dumps(item) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="重复 doc_id"):
        module.load_manifest(path)
