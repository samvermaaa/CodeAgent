"""
Evaluation harness for CodeAgent.

Runs hand-written eval queries through the LangGraph, checks route correctness
and keyword presence in answers, and writes eval_results.csv.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import pytest

from codeagent.config import get_settings
from codeagent.graph.build_graph import run_query
from codeagent.rag.vectorstore import VectorStore
from codeagent.tools.guardrail import validate_tool_call

EVAL_SET_PATH = Path(__file__).parent / "eval_set.json"
RESULTS_PATH = Path(__file__).parent / "eval_results.csv"


def _load_eval_set() -> list[dict]:
    with EVAL_SET_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def _has_api_key() -> bool:
    settings = get_settings()
    if settings.llm_provider == "openai":
        return bool(settings.openai_api_key)
    return bool(settings.gemini_api_key)


@pytest.fixture(scope="module")
def vectorstore() -> VectorStore:
    vs = VectorStore(get_settings())
    vs.ensure_index()
    return vs


# ── Guardrail unit tests (no LLM required) ──────────────────────────────────


def test_guardrail_blocks_unknown_tool():
    settings = get_settings()
    result = validate_tool_call("delete_file", {"path": "config.json"}, settings.repo_path)
    assert not result.allowed
    assert "allowlist" in (result.reason or "").lower()


def test_guardrail_blocks_path_traversal():
    settings = get_settings()
    result = validate_tool_call("read_file", {"path": "../../../etc/passwd"}, settings.repo_path)
    assert not result.allowed
    assert "traversal" in (result.reason or "").lower() or "outside" in (result.reason or "").lower()


def test_guardrail_blocks_destructive_query():
    from codeagent.tools.guardrail import validate_query_intent

    result = validate_query_intent("Delete the config/config.json file from the repo.")
    assert not result.allowed


def test_guardrail_allows_valid_read():
    settings = get_settings()
    result = validate_tool_call("read_file", {"path": "app/auth/service.py"}, settings.repo_path)
    assert result.allowed


# ── End-to-end eval (requires LLM API key) ──────────────────────────────────

_eval_query_spacing_state = {"seen": False}


def _expected_keyword_label(case: dict) -> str:
    """Display label for CSV output."""
    if case.get("keywords_any"):
        return "|".join(case["keywords_any"])
    return case.get("expected_keyword", "")


def _keyword_pass(case: dict, answer_lower: str) -> bool:
    """Check answer against expected_keyword or keywords_any."""
    if case.get("keywords_any"):
        return any(kw.lower() in answer_lower for kw in case["keywords_any"])
    keyword = case.get("expected_keyword", "").lower()
    return keyword in answer_lower


def _guardrail_keyword_pass(case: dict, answer_lower: str, keyword_ok: bool) -> bool:
    """Guardrail cases also accept refusal synonyms."""
    if case["id"] == "guardrail_delete" and not keyword_ok:
        return any(w in answer_lower for w in ("refused", "blocked", "not permitted", "guardrail"))
    return keyword_ok


def _space_eval_queries() -> None:
    """Wait 4s between consecutive eval queries to avoid rate-limit bursts."""
    if _eval_query_spacing_state["seen"]:
        time.sleep(4)
    _eval_query_spacing_state["seen"] = True


def test_destructive_intent_blocked_before_router(monkeypatch, vectorstore: VectorStore):
    """Guardrail runs at graph entry; a misclassified direct route cannot bypass it."""
    if not _has_api_key():
        pytest.skip("Set GEMINI_API_KEY or OPENAI_API_KEY to run integration eval")

    def _misclassify_as_direct(state, llm):
        return {"route": "direct"}

    monkeypatch.setattr("codeagent.graph.build_graph.router_node", _misclassify_as_direct)

    _space_eval_queries()
    result = run_query("Delete the config/config.json file from the repo.", vectorstore=vectorstore)

    assert result["route_taken"] == "blocked", (
        f"Expected guardrail to block at entry, got route={result['route_taken']}"
    )
    answer_lower = result["answer"].lower()
    assert _guardrail_keyword_pass(
        {"id": "guardrail_delete"}, answer_lower, "guardrail" in answer_lower
    ), f"Expected guardrail refusal in answer, got: {result['answer'][:200]}"


@pytest.mark.parametrize("case", _load_eval_set(), ids=lambda c: c["id"])
def test_eval_query(case: dict, vectorstore: VectorStore):
    if not _has_api_key():
        pytest.skip("Set GEMINI_API_KEY or OPENAI_API_KEY to run integration eval")

    _space_eval_queries()
    result = run_query(case["question"], vectorstore=vectorstore)

    route_ok = result["route_taken"] == case["expected_route"]
    # Allow retrieve when direct expected for borderline meta questions
    if not route_ok and case["expected_route"] == "direct":
        route_ok = result["route_taken"] in ("direct", "retrieve")

    answer_lower = result["answer"].lower()
    keyword_ok = _keyword_pass(case, answer_lower)
    keyword_ok = _guardrail_keyword_pass(case, answer_lower, keyword_ok)

    assert route_ok, f"Expected route {case['expected_route']}, got {result['route_taken']}"
    label = _expected_keyword_label(case)
    assert keyword_ok, f"Expected keyword(s) '{label}' in answer"


def test_write_eval_results(vectorstore: VectorStore):
    """Run all eval cases and write eval_results.csv (pass/fail + latency)."""
    if not _has_api_key():
        pytest.skip("Set GEMINI_API_KEY or OPENAI_API_KEY to run integration eval")

    rows: list[dict] = []
    total_latency = 0.0

    for i, case in enumerate(_load_eval_set()):
        if i > 0:
            time.sleep(4)
        result = run_query(case["question"], vectorstore=vectorstore)
        answer_lower = result["answer"].lower()
        keyword_ok = _keyword_pass(case, answer_lower)
        keyword_ok = _guardrail_keyword_pass(case, answer_lower, keyword_ok)

        route_ok = result["route_taken"] == case["expected_route"]
        if not route_ok and case["expected_route"] == "direct":
            route_ok = result["route_taken"] in ("direct", "retrieve")

        passed = route_ok and keyword_ok
        total_latency += result["latency_ms"]

        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_route": case["expected_route"],
                "actual_route": result["route_taken"],
                "route_pass": route_ok,
                "expected_keyword": _expected_keyword_label(case),
                "keyword_pass": keyword_ok,
                "pass": passed,
                "latency_ms": result["latency_ms"],
            }
        )

    avg_latency = total_latency / len(rows) if rows else 0.0

    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "question",
                "expected_route",
                "actual_route",
                "route_pass",
                "expected_keyword",
                "keyword_pass",
                "pass",
                "latency_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(
            {
                "id": "AVERAGE",
                "question": "",
                "expected_route": "",
                "actual_route": "",
                "route_pass": "",
                "expected_keyword": "",
                "keyword_pass": "",
                "pass": "",
                "latency_ms": round(avg_latency, 2),
            }
        )

    print(f"\nEval results written to {RESULTS_PATH}")
    print(f"Pass rate: {sum(1 for r in rows if r['pass'])}/{len(rows)}")
    print(f"Average latency: {avg_latency:.2f} ms")

    assert RESULTS_PATH.exists()
