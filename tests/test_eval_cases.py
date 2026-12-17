"""eval_cases.json stays in step with faqs/. No network and no API key."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_faq import CATEGORIES, expected_files, load_cases, scope

ROOT = Path(__file__).resolve().parents[1]
CASES = load_cases()
CORPUS = {path.name: path.read_text(encoding="utf-8") for path in (ROOT / "faqs").glob("*.md")}


def test_ids_are_unique_and_categories_known():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids))
    assert all(case["category"] in CATEGORIES for case in CASES)
    assert all(case["question"].strip() for case in CASES)


def test_every_faq_file_is_an_expected_source():
    covered = set().union(*(expected_files(case) for case in CASES))
    assert sorted(set(CORPUS) - covered) == []


@pytest.mark.parametrize("case", CASES, ids=lambda case: f"{case['id']}-{case['name']}")
def test_case_matches_the_corpus(case):
    if scope(case) != "in":
        assert not case.get("sources") and not case.get("needles")
        if case["category"] == "near-miss":
            assert case.get("absent"), "a near-miss names the terms the FAQ must not cover"
        corpus = "\n".join(CORPUS.values()).lower()
        for term in case.get("absent", []):
            assert term.lower() not in corpus, f"{term!r} is in faqs/ now, so case {case['id']} is answerable"
        return
    files = expected_files(case)
    assert files and files <= set(CORPUS), f"unknown files: {sorted(files - set(CORPUS))}"
    assert case.get("needles"), "an answered case needs at least one needle"
    if case["category"] == "reasoning":
        return  # the answer is computed, so the needle need not appear in the text
    text = "\n".join(CORPUS[name] for name in files).lower()
    for needle in case["needles"]:
        assert needle.lower() in text, f"{needle!r} is not in {sorted(files)}"
