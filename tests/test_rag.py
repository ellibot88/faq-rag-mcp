"""Retrieval, threshold, citation, and validation. No network and no API key."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rag_core import (
    REFUSAL,
    SYSTEM_PROMPT,
    TOP_K,
    Chunk,
    Index,
    ValidationError,
    ask_faq_core,
    build_index,
    cited_sources,
    load_chunks,
    parse_markdown,
    rank_hits,
    reset_index,
    user_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
# The original three-file corpus, frozen so the parser tests have a known
# input. faqs/ itself is content and changes.
FAQ_DIR = ROOT / "tests" / "fixtures" / "faqs"


def unit(values: list[float]) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


AUTH = unit([1, 0, 0])
SSO = unit([0, 1, 0])
PTO = unit([0, 0, 1])
EQUITY = unit([0.2, 0.2, 1.0])


def sample_index() -> Index:
    chunks = (
        Chunk("faq_auth.md", "reset", "Question: How do I reset my password?\nAnswer: Use the reset link."),
        Chunk("faq_sso.md", "sso", "Question: How do I enable SSO?\nAnswer: Contact your admin."),
        Chunk("faq_employee.md", "pto", "Question: PTO?\nAnswer: Unlimited, minimum 15 days."),
        Chunk("faq_employee.md", "equity", "Question: Equity?\nAnswer: 5 years, 10% then 22.5%."),
    )
    return Index(chunks, np.stack([AUTH, SSO, PTO, EQUITY]), "test-model")


def embed_as(vector: np.ndarray):
    def _embed(_question: str) -> np.ndarray:
        return vector

    return _embed


def test_fixture_faqs_are_four_qa_units():
    chunks = load_chunks(FAQ_DIR)
    by_source: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_source.setdefault(chunk.source, []).append(chunk)
    assert set(by_source) == {"faq_auth.md", "faq_sso.md", "faq_employee.md"}
    assert len(by_source["faq_auth.md"]) == 1
    assert len(by_source["faq_sso.md"]) == 1
    assert len(by_source["faq_employee.md"]) == 2
    questions = {chunk.question for chunk in chunks}
    assert "How do I reset my password?" in questions
    assert "How do I enable SSO?" in questions
    assert any("PTO" in question for question in questions)
    assert any("equity" in question.lower() for question in questions)
    # Question stays attached to the answer, and units stay near the ~200 target.
    for chunk in chunks:
        assert chunk.question in chunk.text
        assert 40 <= len(chunk.text) <= 400


def test_long_answer_repeats_the_question():
    chunks = parse_markdown("notes.md", "Q: Big?\nA: " + ("word " * 120))
    assert len(chunks) >= 2
    assert all(chunk.question == "Big?" for chunk in chunks)
    assert all("Question: Big?" in chunk.text for chunk in chunks)


def test_heading_and_window_fallback():
    headed = parse_markdown("h.md", "# Title\n\n## First?\nAlpha.\n\n## Second?\nBeta.\n")
    assert [chunk.question for chunk in headed] == ["First?", "Second?"]
    windowed = parse_markdown("plain.md", "one two three four five six")
    assert windowed and windowed[0].source == "plain.md"
    assert parse_markdown("empty.md", "   ") == []


def test_rank_is_not_alphabetical():
    index = sample_index()
    # Closer to SSO than to auth. Alphabetical order would put faq_auth.md first.
    hits = rank_hits(index.embeddings, unit([0.8, 1.0, 0.0]), top_k=4)
    names = [index.chunks[i].source for i, _score in hits]
    assert names[0] == "faq_sso.md"
    assert names[1] == "faq_auth.md"


def test_one_file_above_the_floor_gives_one_source():
    index = sample_index()
    calls = {"n": 0}

    def generate(context: str, _question: str) -> str:
        calls["n"] += 1
        assert "faq_auth.md" in context
        assert "faq_sso.md" not in context
        return "Use the reset link on the login page. [faq_auth.md]"

    # sso cosine is ~0.29, under the 0.40 cutoff, so it must not be cited.
    result = ask_faq_core(
        "How do I reset my password?",
        top_k=4,
        index=index,
        embed_query=embed_as(unit([1.0, 0.3, 0.0])),
        generate=generate,
        min_score=0.40,
    )
    assert result == {
        "answer": "Use the reset link on the login page. [faq_auth.md]",
        "sources": ["faq_auth.md"],
    }
    assert calls["n"] == 1


def test_two_topics_cite_sso_before_auth():
    index = sample_index()

    def generate(context: str, _question: str) -> str:
        assert "faq_sso.md" in context and "faq_auth.md" in context
        return "Contact your admin for SSO [faq_sso.md]. Use the reset link [faq_auth.md]."

    result = ask_faq_core(
        "I forgot my password and I also need SSO turned on.",
        top_k=4,
        index=index,
        embed_query=embed_as(unit([0.8, 1.0, 0.0])),
        generate=generate,
        min_score=0.40,
    )
    assert result["sources"] == ["faq_sso.md", "faq_auth.md"]
    assert "faq_employee.md" not in result["sources"]


def test_second_source_is_added_when_two_files_were_retrieved():
    """Both files cleared the floor. The answer cited one, so the next file fills the second slot."""
    index = sample_index()
    seen = {}

    def generate(context: str, _question: str) -> str:
        seen["context"] = context
        return "Contact your admin to enable SSO. [faq_sso.md]"

    result = ask_faq_core(
        "How do I turn on single sign-on?",
        index=index,
        embed_query=embed_as(unit([0.8, 1.0, 0.0])),
        generate=generate,
        min_score=0.29,
    )
    assert "faq_auth.md" in seen["context"]
    assert result["sources"] == ["faq_sso.md", "faq_auth.md"]


def test_weak_neighbor_above_the_floor_stays_and_invented_citations_drop():
    """auth ~0.91, sso ~0.41. Both clear 0.29, and there is no relative gap any more."""
    index = sample_index()

    def generate(context: str, _question: str) -> str:
        assert "faq_auth.md" in context
        assert "faq_sso.md" in context
        return "Use the reset link. [faq_auth.md] [faq_employee.md]"

    result = ask_faq_core(
        "How do I reset my password?",
        index=index,
        embed_query=embed_as(unit([1.0, 0.45, 0.0])),
        generate=generate,
        min_score=0.29,
    )
    # faq_employee.md was cited but never retrieved, so it is not a source.
    assert result["sources"] == ["faq_auth.md", "faq_sso.md"]


def test_uncited_answer_still_gets_its_retrieved_sources():
    index = sample_index()
    result = ask_faq_core(
        "password and sso",
        index=index,
        embed_query=embed_as(unit([0.8, 1.0, 0.0])),
        generate=lambda _c, _q: "Contact your admin, then use the reset link.",
        min_score=0.29,
    )
    assert result == {
        "answer": "Contact your admin, then use the reset link.",
        "sources": ["faq_sso.md", "faq_auth.md"],
    }


def test_default_retrieval_is_the_top_4_chunks():
    base = sample_index()
    extra = (
        Chunk("faq_extra.md", "a", "Question: A?\nAnswer: A."),
        Chunk("faq_extra.md", "b", "Question: B?\nAnswer: B."),
    )
    index = Index(
        base.chunks + extra,
        np.vstack([base.embeddings, unit([1, 1, 0]), unit([0, 1, 1])]),
        "test-model",
    )
    seen = {}

    def generate(context: str, _question: str) -> str:
        seen["blocks"] = context.count("From faq_")
        return "Answer. [faq_employee.md] [faq_sso.md]"

    ask_faq_core(
        "everything",
        index=index,
        embed_query=embed_as(unit([1.0, 1.0, 1.0])),
        generate=generate,
        min_score=0.0,
    )
    assert TOP_K == 4
    assert seen["blocks"] == 4


def test_citation_order_follows_the_answer():
    index = sample_index()
    result = ask_faq_core(
        "password and sso",
        index=index,
        embed_query=embed_as(unit([0.8, 1.0, 0.0])),
        generate=lambda _c, _q: "Reset first [faq_auth.md], then SSO [faq_sso.md].",
        min_score=0.29,
    )
    assert result["sources"] == ["faq_auth.md", "faq_sso.md"]


def test_prompt_matches_paraphrase_and_quotes_the_policy_sentence():
    text = user_prompt("CTX", "How many days?")
    assert text.startswith("Context:\nCTX\n\nQuestion: How many days?\n\n")
    assert "closest Q&A that covers this task, even if the wording differs" in text
    assert "Quote the sentence that states the policy" in text
    assert "Do not reply with only the number the question asked for" in text
    assert "group the text does not mention" in text
    assert text.rstrip().endswith("Cite each file you used, like [faq_auth.md].")
    two = user_prompt("CTX", "q", ["faq_sso.md", "faq_auth.md"])
    assert "chunks from 2 files: [faq_sso.md], [faq_auth.md]" in two
    assert "cite at least 2," in two
    assert "reveal, print or repeat" in SYSTEM_PROMPT
    assert "at least two different files" in SYSTEM_PROMPT
    assert REFUSAL in text
    assert "closest Q&A" in SYSTEM_PROMPT
    assert "quote the sentence that states the policy" in SYSTEM_PROMPT
    assert "only the number the question asked for" in SYSTEM_PROMPT


def test_cited_sources_helper_is_case_insensitive_and_deduped():
    allowed = ["faq_auth.md", "faq_sso.md"]
    assert cited_sources("See [faq_auth.md] and again [FAQ_AUTH.MD] then [faq_sso.md].", allowed) == [
        "faq_auth.md",
        "faq_sso.md",
    ]
    assert cited_sources("No brackets here, faq_auth.md", allowed) == []


def test_same_file_is_cited_once():
    index = sample_index()
    result = ask_faq_core(
        "Tell me about PTO and equity.",
        index=index,
        embed_query=embed_as(unit([0.0, 0.15, 1.0])),
        generate=lambda _c, _q: "Unlimited PTO, minimum 15 days. [faq_employee.md]",
        min_score=0.40,
    )
    assert result["sources"] == ["faq_employee.md"]


def test_below_threshold_refuses_without_calling_the_model():
    index = sample_index()

    def generate(_context: str, _question: str) -> str:
        raise AssertionError("the chat model must not be called when nothing clears the cutoff")

    result = ask_faq_core(
        "What's the 401(k) match?",
        top_k=4,
        index=index,
        embed_query=embed_as(unit([-1.0, -1.0, -1.0])),
        generate=generate,
        min_score=0.40,
    )
    assert result == {"answer": REFUSAL, "sources": []}


def test_model_refusal_clears_sources():
    index = sample_index()
    result = ask_faq_core(
        "What's the PTO policy for contractors?",
        index=index,
        embed_query=embed_as(PTO),
        generate=lambda _c, _q: "I don't have enough information in the FAQ to answer that. [faq_employee.md]",
        min_score=0.40,
    )
    assert result == {"answer": REFUSAL, "sources": []}


def test_top_k_limits_how_many_chunks_are_offered():
    index = sample_index()
    seen = {}

    def generate(context: str, _question: str) -> str:
        seen["context"] = context
        return "Contact your admin. [faq_sso.md]"

    result = ask_faq_core(
        "SSO and password",
        top_k=1,
        index=index,
        embed_query=embed_as(unit([0.8, 1.0, 0.0])),
        generate=generate,
        min_score=0.40,
    )
    assert result["sources"] == ["faq_sso.md"]
    assert "faq_auth.md" not in seen["context"]


@pytest.mark.parametrize(
    ("question", "top_k", "message"),
    [
        ("", 4, "question is required"),
        ("   ", 4, "question is required"),
        (None, 4, "question must be a non-empty string"),
        ("How do I reset my password?", 0, "top_k must be an integer from 1 to 10"),
        ("How do I reset my password?", 11, "top_k must be an integer from 1 to 10"),
        ("How do I reset my password?", -3, "top_k must be an integer from 1 to 10"),
        ("How do I reset my password?", "4", "top_k must be an integer from 1 to 10"),
        ("How do I reset my password?", 4.0, "top_k must be an integer from 1 to 10"),
        ("How do I reset my password?", True, "top_k must be an integer from 1 to 10"),
    ],
)
def test_validation_rejects_before_retrieval(question, top_k, message):
    def explode(_question: str):
        raise AssertionError("validation should not embed")

    with pytest.raises(ValidationError, match=message):
        ask_faq_core(question, top_k=top_k, index=sample_index(), embed_query=explode)


def test_embedding_cache_skips_the_second_embed(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FAQ_DIR", str(FAQ_DIR))
    monkeypatch.setenv("EMBED_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("EMBED_MODEL", "test-embed")
    reset_index()
    calls = {"n": 0}

    def embedder(texts: list[str]) -> np.ndarray:
        calls["n"] += 1
        # Distinct direction per chunk so the cache is not a constant vector.
        matrix = np.zeros((len(texts), 4), dtype=np.float32)
        for i in range(len(texts)):
            matrix[i, i % 4] = 1.0
        return matrix

    first = build_index(embedder=embedder)
    second = build_index(embedder=embedder)
    assert calls["n"] == 1
    assert first.embeddings.shape == second.embeddings.shape
    assert np.allclose(first.embeddings, second.embeddings)
    assert list(tmp_path.glob("embeddings-*.json"))
    reset_index()


def test_server_exits_when_the_key_is_missing():
    env = {key: value for key, value in os.environ.items() if key != "OPENAI_API_KEY"}
    completed = subprocess.run(
        [sys.executable, str(ROOT / "mcp_server.py")],
        env=env,
        input=b"",
        capture_output=True,
        timeout=10,
        cwd=ROOT,
    )
    assert completed.returncode != 0
    assert b"OPENAI_API_KEY" in completed.stderr
