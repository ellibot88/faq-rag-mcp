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
        lambda question: {"answer": "Use the reset link.", "sources": ["faq_auth.md"]},
    )
    response = client.post("/ask", json={"question": "How do I reset my password?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Use the reset link.", "sources": ["faq_auth.md"]}


def test_top_k_is_fixed_at_4(monkeypatch):
    seen = []
    monkeypatch.setattr(
        api_server,
        "ask_faq_core",
        lambda question: seen.append(question) or {"answer": "a", "sources": []},
    )
    for body in ({"question": "q"}, {"question": "q", "top_k": 4}, {"question": "q", "top_k": None}):
        assert client.post("/ask", json=body).status_code == 200, body
    assert seen == ["q", "q", "q"]


def test_empty_and_whitespace_questions_are_400():
    for body in ({"question": ""}, {"question": "   "}, {}, {"question": 12}):
        response = client.post("/ask", json=body)
        assert response.status_code == 400, body
        assert response.status_code != 422


def test_top_k_other_than_4_is_400_not_422():
    for top_k in (0, 1, 6, 10, 11, -1, "4", 4.5, True):
        response = client.post(
            "/ask",
            json={"question": "How do I reset my password?", "top_k": top_k},
        )
        assert response.status_code == 400, top_k
        assert "top_k is fixed at 4" in response.json()["detail"]


def test_bad_json_is_400():
    response = client.post(
        "/ask",
        content=b"not-json",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400


def test_upstream_failure_is_500_and_hides_the_message(monkeypatch):
    def boom(question):
        raise UpstreamError("OpenAI rejected OPENAI_API_KEY (401). sk-secret")

    monkeypatch.setattr(api_server, "ask_faq_core", boom)
    response = client.post("/ask", json={"question": "How do I reset my password?"})
    assert response.status_code == 500
    assert "sk-secret" not in response.text
    assert "401" not in response.text
