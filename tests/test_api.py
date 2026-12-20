from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_returns_structured_response(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_answer_question(question: str, top_k: int = 5) -> dict:
        return {
            "answer": "测试回答 [1]",
            "citations": [
                {
                    "id": 1,
                    "source": "sample.md",
                    "title": "Sample",
                    "section": "Sample",
                    "page": "",
                    "score": 0.9,
                    "chunk_id": "sample:s001:c001",
                    "doc_id": "sample",
                }
            ],
            "latency_ms": 1.2,
            "refused": False,
            "invalid_citation_ids": [],
        }

    monkeypatch.setattr(routes, "answer_question", fake_answer_question)

    response = client.post(
        "/query",
        json={"question": "测试问题", "top_k": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "测试回答 [1]"
    assert body["citations"][0]["score"] == 0.9
    assert body["refused"] is False
    assert body["invalid_citation_ids"] == []


def test_query_rejects_blank_question(client: TestClient) -> None:
    response = client.post("/query", json={"question": "   "})
    assert response.status_code == 422


def test_query_rejects_invalid_top_k(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"question": "测试", "top_k": 0},
    )
    assert response.status_code == 422


def test_upload_appends_manifest(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    manifest = tmp_path / "manifest.jsonl"

    monkeypatch.setattr(routes, "DOCS_DIR", docs)
    monkeypatch.setattr(routes, "MANIFEST_FILE", manifest)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.md",
                b"# Sample\n\nbody",
                "text/markdown",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["doc_id"] == "sample"
    assert (docs / "sample.md").exists()
    assert len(manifest.read_text(encoding="utf-8").splitlines()) == 1

    duplicate = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.md",
                b"# Sample\n\nbody",
                "text/markdown",
            )
        },
    )
    assert duplicate.status_code == 409


def test_index_build_returns_stats(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        routes,
        "rebuild_index",
        lambda: {
            "documents": 15,
            "blocks": 370,
            "chunks": 656,
            "index_count": 656,
            "index_dim": 1024,
        },
    )

    response = client.post("/index/build")

    assert response.status_code == 200
    body = response.json()
    assert body["index_count"] == 656
    assert body["index_dim"] == 1024