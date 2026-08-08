import pandas as pd

from scripts import backend_server
from scripts.review_store import REVIEW_COLUMNS, write_reviews


def test_retrieval_debug_rejects_invalid_top_k():
    client = backend_server.app.test_client()

    response = client.post(
        "/retrieval_debug",
        json={"review_text": "객실이 깨끗했습니다", "top_k": "invalid"},
    )

    assert response.status_code == 400
    assert "top_k" in response.get_json()["error"]


def test_save_draft_rejects_non_numeric_id_without_changing_file(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = str(data_dir / "reviews.csv")
    original = pd.DataFrame([{
        "timestamp": "2026-01-01T00:00:00+00:00",
        "name": "tester",
        "rating": 5,
        "review": "좋았습니다",
        "saved_draft": "",
        "sentiment": "긍정",
        "urgency": "낮음",
    }], columns=REVIEW_COLUMNS)
    write_reviews(csv_path, original)
    monkeypatch.setattr(backend_server, "project_root", str(tmp_path))

    response = backend_server.app.test_client().post(
        "/save_draft",
        json={"review_id": "not-a-number", "draft_text": "변경하면 안 됨"},
    )

    assert response.status_code == 400
    assert pd.read_csv(csv_path).loc[0, "review"] == "좋았습니다"


def test_sentiment_ratio_excludes_unclassified_rows(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows = pd.DataFrame([
        {
            "timestamp": "2026-01-01T00:00:00+00:00",
            "name": "classified",
            "rating": 5,
            "review": "좋았습니다",
            "saved_draft": "",
            "sentiment": "긍정",
            "urgency": "낮음",
        },
        {
            "timestamp": "2026-01-02T00:00:00+00:00",
            "name": "unclassified",
            "rating": 3,
            "review": "분류 실패",
            "saved_draft": "",
            "sentiment": "",
            "urgency": "",
        },
    ], columns=REVIEW_COLUMNS)
    write_reviews(str(data_dir / "reviews.csv"), rows)
    monkeypatch.setattr(backend_server, "project_root", str(tmp_path))

    response = backend_server.app.test_client().get("/analysis_data")

    assert response.status_code == 200
    assert response.get_json()["sentiment_ratio"] == {
        "positive": 100.0,
        "negative": 0.0,
        "neutral": 0.0,
    }


def test_generate_draft_returns_rag_explanation_without_raw_evidence(monkeypatch):
    evidence = {
        "items": [{
            "rank": 1,
            "index": 2,
            "score": 0.42,
            "lexical_score": 0.42,
            "semantic_score": 0.0,
            "content": "위생 문제는 먼저 사과하고 즉시 점검합니다.",
        }],
        "context": "위생 문제는 먼저 사과하고 즉시 점검합니다.",
    }
    monkeypatch.setattr(backend_server, "draft_agent_llm", object())
    monkeypatch.setattr(
        backend_server,
        "retrieve_guidelines_with_scores",
        lambda _review, top_k=3: evidence,
    )
    monkeypatch.setattr(
        backend_server,
        "generate_guide",
        lambda _review, context, top_k=3: "작성 가이드",
    )
    monkeypatch.setattr(
        backend_server,
        "generate_public_reply",
        lambda _review, context, variant_hint=False: "답변 초안",
    )
    monkeypatch.setattr(
        backend_server,
        "generate_rag_explanation",
        lambda _review, evidence, guide, draft: "[판단 요약]\n위생 문제를 우선 확인했습니다.",
    )
    monkeypatch.setattr(
        backend_server,
        "ensure_original_draft",
        lambda draft, *_args, **_kwargs: {
            "draft": draft,
            "max_similarity": 0.0,
            "regenerated": False,
        },
    )

    response = backend_server.app.test_client().post(
        "/generate_draft",
        json={"review_text": "객실에서 벌레가 나왔습니다."},
    )

    assert response.status_code == 200
    body = response.get_json()
    assert "위생 문제를 우선 확인" in body["rag_explanation"]
    assert body["guideline_count"] == 1
    assert "guideline_items" not in body
    assert "guideline_context" not in body

    def fail_explanation(*_args, **_kwargs):
        raise RuntimeError("설명 생성 실패")

    monkeypatch.setattr(backend_server, "generate_rag_explanation", fail_explanation)
    fallback_response = backend_server.app.test_client().post(
        "/generate_draft",
        json={"review_text": "객실에서 벌레가 나왔습니다."},
    )
    assert fallback_response.status_code == 200
    assert fallback_response.get_json()["rag_explanation"] == ""
