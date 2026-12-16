"""HTTP wrapper: 400 on bad input, two-key success body, 500 without internals."""

from __future__ import annotations

from fastapi.testclient import TestClient

import api_server
from rag_core import REFUSAL, UpstreamError

client = TestClient(api_server.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_exactly_two_keys(monkeypatch):
    monkeypatch.setattr(
        api_server,
        "ask_faq_core",
        lambda question, top_k=4: {"answer": "Use the reset link.", "sources": ["faq_auth.md"]},
    )
    response = client.post("/ask", json={"question": "How do I reset my password?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Use the reset link.", "sources": ["faq_auth.md"]}


def test_omitted_top_k_defaults_to_4(monkeypatch):
    seen = {}

    def fake(question, top_k=4):
        seen["top_k"] = top_k
        seen["question"] = question
        return {"answer": REFUSAL, "sources": []}

    monkeypatch.setattr(api_server, "ask_faq_core", fake)
    response = client.post("/ask", json={"question": "  How do I reset my password?  "})
    assert response.status_code == 200
    assert seen == {"top_k": 4, "question": "How do I reset my password?"}


def test_empty_and_whitespace_questions_are_400():
    for body in ({"question": ""}, {"question": "   "}, {}, {"question": 12}):
        response = client.post("/ask", json=body)
        assert response.status_code == 400, body
        assert response.status_code != 422


def test_top_k_out_of_range_is_400_not_422():
    for top_k in (0, 11, -1, "4", 4.5, True):
        response = client.post(
            "/ask",
            json={"question": "How do I reset my password?", "top_k": top_k},
        )
        assert response.status_code == 400, top_k
        assert "top_k" in response.json()["detail"]


def test_bad_json_is_400():
    response = client.post(
        "/ask",
        content=b"not-json",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400


def test_upstream_failure_is_500_and_hides_the_message(monkeypatch):
    def boom(question, top_k=4):
        raise UpstreamError("OpenAI rejected OPENAI_API_KEY (401). sk-secret")

    monkeypatch.setattr(api_server, "ask_faq_core", boom)
    response = client.post("/ask", json={"question": "How do I reset my password?"})
    assert response.status_code == 500
    assert "sk-secret" not in response.text
    assert "401" not in response.text
