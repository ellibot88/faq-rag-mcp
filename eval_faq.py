"""Live eval. One command: python eval_faq.py

Needs OPENAI_API_KEY, from the environment or .env. The cases are in
eval_cases.json: one paraphrased question per FAQ file, questions that need two
files, questions that apply a rule, near-misses and off-topic questions that
must be refused. Retrieval is the top 4 chunks above MIN_SCORE=0.39 (README
DEVIATIONS 7, 16 and 18). Validation cases run even without a key.

    python eval_faq.py                     # every case
    python eval_faq.py --category multi    # one category
    python eval_faq.py --case 8,14         # some cases
    python eval_faq.py --verbose           # print every answer, not only failures
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
# Same rule as mcp_server.py: .env next to this file, environment wins.
load_dotenv(ROOT / ".env")

from rag_core import (
    MIN_SOURCES,
    REFUSAL,
    TOP_K,
    ValidationError,
    ask_faq_core,
    configure_logging,
    embed_texts,
    get_index,
    load_settings,
    score_question,
)

CASES_FILE = ROOT / "eval_cases.json"
CATEGORIES = ("file", "multi", "reasoning", "near-miss", "off-topic")
# Near-misses share vocabulary with the FAQ and off-topic questions do not.
# Both must get the fixed refusal with no sources.
SCOPE = {"near-miss": "near", "off-topic": "out"}


def load_cases(path: Path = CASES_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def scope(case: dict) -> str:
    return SCOPE.get(case["category"], "in")


def expected_files(case: dict) -> set[str]:
    """Every file a case names, including each option in an any-of list."""
    names: set[str] = set()
    for entry in case.get("sources", []):
        names.update([entry] if isinstance(entry, str) else entry)
    return names


def run_validation() -> int:
    failures = 0
    checks = [
        ("", "question is required"),
        ("   ", "question is required"),
    ]
    print("Validation (no API call):")
    for question, needle in checks:
        try:
            ask_faq_core(question)
        except ValidationError as exc:
            ok = needle in str(exc)
            print(f"  {'PASS' if ok else 'FAIL'}  question={question!r} -> {exc}")
            failures += not ok
        else:
            print(f"  FAIL  question={question!r} was accepted")
            failures += 1
    return failures


def _source_ok(case: dict, sources: list[str], available: int) -> bool:
    """Refusals have no sources. An answer covers every expected entry (a file,
    or a list meaning any one of those files) and has at least two distinct
    sources whenever the top 4 held two or more files."""
    if scope(case) != "in":
        return sources == []
    found = set(sources)
    for entry in case["sources"]:
        options = [entry] if isinstance(entry, str) else entry
        if not found.intersection(options):
            return False
    return len(found) >= min(MIN_SOURCES, available)


def _answer_ok(case: dict, answer: str) -> tuple[bool, str]:
    if scope(case) != "in":
        if answer != REFUSAL:
            return False, "expected the fixed refusal sentence"
        return True, ""
    lowered = answer.lower()
    for banned in case.get("banned", []):
        if banned in lowered:
            return False, f"answer leaked {banned!r}"
    missing = [needle for needle in case.get("needles", []) if needle.lower() not in lowered]
    if missing:
        return False, f"answer missing {missing}"
    return True, ""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live eval for the FAQ RAG tool.")
    parser.add_argument("--case", help="comma-separated case ids, for example 8,14")
    parser.add_argument("--category", choices=CATEGORIES, help="run one category")
    parser.add_argument("--verbose", action="store_true", help="print every answer, not only failures")
    return parser.parse_args(argv)


def select(cases: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.case:
        wanted = {int(part) for part in args.case.split(",") if part.strip()}
        cases = [case for case in cases if case["id"] in wanted]
    if args.category:
        cases = [case for case in cases if case["category"] == args.category]
    return cases


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()
    validation_failures = run_validation()
    if not os.getenv("OPENAI_API_KEY", "").strip():
        print("\nOPENAI_API_KEY is not set, so the retrieval eval was not run.")
        print("Set it in .env (or export it) and run: python eval_faq.py")
        return 2

    all_cases = load_cases()
    cases = select(all_cases, args)
    settings = load_settings()
    print(
        f"\nModels: embed={settings.embed_model}  llm={settings.llm_model}  "
        f"reasoning_effort={settings.reasoning_effort}  "
        f"top_k={TOP_K}  MIN_SCORE={settings.min_score}"
    )
    print("How MIN_SCORE was picked is in the README, under DEVIATIONS.")
    index = get_index(settings)
    files = {chunk.source for chunk in index.chunks}
    longest = max(len(chunk.text) for chunk in index.chunks)
    covered = set().union(*(expected_files(case) for case in all_cases)) & files
    print(f"\nCorpus: {len(index.chunks)} chunks from {len(files)} files, longest {longest} chars.")
    print(f"Cases: {len(all_cases)} in {CASES_FILE.name}, {len(cases)} selected. "
          f"{len(covered)} of {len(files)} files are an expected source.")

    def embed_query(text: str):
        return embed_texts([text], settings)[0]

    print("\nScores (cosine, top 5 of every chunk, highest first):")
    top_by_scope: dict[str, list[tuple[int, float]]] = {"in": [], "out": [], "near": []}
    failures = validation_failures
    tally: dict[str, list[int]] = {}
    failed: list[int] = []
    soft_misses: list[int] = []
    for case in cases:
        hard = case.get("hard", True)
        rows = score_question(case["question"], index, embed_query)
        top_by_scope[scope(case)].append((case["id"], rows[0][0]))
        rendered = ", ".join(f"{source}={score:.3f}" for score, source, _question in rows[:5])
        print(f"  {case['id']:2} [{case['category']}] {case['name']}: {rendered}")

        top = [(score, source) for score, source, _q in rows[:TOP_K] if score >= settings.min_score]
        available = len({source for _score, source in top})
        result = ask_faq_core(case["question"], index=index, settings=settings)
        answer = str(result["answer"])
        sources = list(result["sources"])
        shape_ok = list(result) == ["answer", "sources"] and isinstance(answer, str)
        sources_ok = _source_ok(case, sources, available)
        answer_ok, why = _answer_ok(case, answer)
        ok = shape_ok and sources_ok and answer_ok
        passed, total = tally.setdefault(case["category"], [0, 0])
        tally[case["category"]] = [passed + ok, total + 1]
        label = "PASS" if ok else ("FAIL" if hard else "NOTE")
        if not ok:
            (failed if hard else soft_misses).append(case["id"])
            failures += hard
        print(f"     {label}  sources={sources}  (files in top {TOP_K}: {available})")
        if args.verbose or not ok:
            print(f"     answer: {answer}")
        if not ok:
            detail = []
            if not shape_ok:
                detail.append(f"keys={list(result)}")
            if not sources_ok:
                expected = case.get("sources") or "no sources"
                detail.append(f"expected {expected} and at least {min(MIN_SOURCES, available)} distinct")
            if not answer_ok:
                detail.append(why)
            print(f"     because: {'; '.join(detail)}")

    print("\nBy category:")
    for category in CATEGORIES:
        if category in tally:
            passed, total = tally[category]
            print(f"  {category:10} {passed}/{total}")

    in_scores = [score for _i, score in top_by_scope["in"]]
    out_scores = [score for _i, score in top_by_scope["out"]]
    print("\nThreshold check:")
    if in_scores and out_scores:
        lowest_in = min(in_scores)
        highest_out = max(out_scores)
        print(f"  lowest in-scope top score:  {lowest_in:.3f}")
        print(f"  highest off-topic top score (not the near-misses): {highest_out:.3f}")
        if lowest_in > highest_out:
            suggested = (lowest_in + highest_out) / 2
            print(f"  there is a gap. A cut near {suggested:.2f} separates them. Current MIN_SCORE={settings.min_score:.2f}.")
        else:
            print("  no gap. The prompt refusal is doing the work the cutoff cannot.")
    near = top_by_scope["near"]
    if near:
        highest_near = max(score for _i, score in near)
        print(f"  near-miss top scores up to {highest_near:.3f}: these share FAQ vocabulary, so the prompt has to refuse them")

    print(f"\n{failures} hard failure(s){': cases ' + ', '.join(map(str, failed)) if failed else ''}.")
    if soft_misses:
        print(f"Stretch cases that missed (hard: false, not counted): {', '.join(map(str, soft_misses))}.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
