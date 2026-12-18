"""Evaluation runner for AskBiz: routing accuracy, answer correctness, and RAG ablations."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.loop import AgentResult, run_agent
from app.agent.prompts import ABSTENTION_PHRASE
from app.config import get_settings
from app.llm.base import EmbeddingProvider, LLMProvider
from app.llm.factory import get_embedding_provider, get_llm_provider
from app.rag.reranker import GeminiReranker
from app.rag.retriever import retrieve
from app.tools.sql_tool import sql_query

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS_PATH = Path(__file__).with_name("questions.json")
DEFAULT_OUTPUT_PATH = Path(__file__).with_name("last_results.json")

_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


class _CachedEmbeddingProvider(EmbeddingProvider):
    """In-memory query embedding cache to minimize Gemini API calls across ablation modes."""

    def __init__(self, inner: EmbeddingProvider) -> None:
        self._inner = inner
        self._query_cache: dict[str, list[float]] = {}

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if text not in self._query_cache:
            self._query_cache[text] = self._inner.embed_query(text)
        return self._query_cache[text]


def _extract_numbers(text: str) -> list[float]:
    numbers: list[float] = []
    for raw in _NUMBER_RE.findall(text):
        try:
            numbers.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return numbers


def _normalize_text(text: str) -> str:
    return text.lower().replace("_", " ").replace(",", "")


def _check_keywords(answer: str, facts: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify required_keywords and any_of_keywords against answer text."""
    norm_answer = _normalize_text(answer)
    answer_nums = _extract_numbers(answer)
    failures: list[str] = []

    if facts.get("is_abstention"):
        phrase = str(facts.get("exact_phrase", ABSTENTION_PHRASE)).lower()
        if phrase not in answer.lower():
            failures.append(f"Missing exact abstention phrase: {phrase!r}")
        return not failures, failures

    for kw in facts.get("required_keywords", []):
        kw_str = str(kw)
        kw_norm = _normalize_text(kw_str)
        if kw_norm in norm_answer:
            continue
        # Numeric fallback for keywords like "1000" matching "1,000" or "1000.0"
        try:
            kw_num = float(kw_str.replace(",", "").replace("$", "").replace("%", ""))
            if any(abs(n - kw_num) <= 0.05 for n in answer_nums):
                continue
        except ValueError:
            pass
        failures.append(f"Missing keyword {kw_str!r}")

    any_of = facts.get("any_of_keywords", [])
    if any_of:
        matched_any = any(_normalize_text(str(opt)) in norm_answer for opt in any_of)
        if not matched_any:
            failures.append(f"Missing any-of keywords {any_of!r}")

    return not failures, failures


def _check_sql_ground_truth(
    expected_sql: str | None,
    result: AgentResult,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Compare agent SQL results/answer against live ground truth from expected_sql."""
    if not expected_sql:
        return True, [], []

    gt = sql_query(expected_sql)
    if gt.get("error"):
        return False, [f"Ground-truth SQL failed: {gt['error']}"], []

    gt_rows: list[dict[str, Any]] = gt.get("rows", [])
    successful_sql = [q for q in result.sql_queries if q.error is None]
    if not successful_sql:
        return False, ["Agent produced no successful SQL query."], gt_rows

    combined_surface = result.answer + "\n" + json.dumps([q.rows for q in successful_sql])
    norm_surface = _normalize_text(combined_surface)
    surface_numbers = _extract_numbers(combined_surface)

    failures: list[str] = []
    # Check key numeric values and string labels from top 3 ground-truth rows
    for row in gt_rows[:3]:
        for col, val in row.items():
            if val is None or col.lower() == "id":
                continue
            if isinstance(val, (int, float)):
                target = float(val)
                tol = max(0.05, 0.005 * abs(target))
                if not any(abs(cand - target) <= tol for cand in surface_numbers):
                    failures.append(f"Missing SQL numeric value {col}={val}")
            elif isinstance(val, str) and len(val.strip()) >= 3:
                label = _normalize_text(val.strip())
                # Match full label or leading product word if shortened in prose
                first_token = label.split()[0] if label.split() else label
                if label not in norm_surface and first_token not in norm_surface:
                    failures.append(f"Missing SQL string label {col}={val!r}")

    return not failures, failures, gt_rows


def _judge_mixed_with_gemini(
    llm: LLMProvider,
    question: str,
    answer: str,
    gt_rows: list[dict[str, Any]],
    facts: dict[str, Any],
    expected_source_file: str | None,
) -> tuple[bool | None, str]:
    """Optional Gemini LLM-as-judge check for mixed SQL + document synthesis."""
    prompt = (
        "Evaluate whether the assistant answer is factually grounded and correctly combines "
        "the database ground truth and store policy facts.\n\n"
        f"Question: {question}\n"
        f"Expected Policy Source: {expected_source_file}\n"
        f"Ground-Truth SQL Rows: {json.dumps(gt_rows, default=str)}\n"
        f"Required Facts: {json.dumps(facts)}\n"
        f"Assistant Answer: {answer}\n\n"
        'Return JSON only: {"pass": true or false, "reason": "short explanation"}'
    )
    try:
        resp = llm.generate_json(
            prompt=prompt,
            system_prompt="You are a strict factual grading judge. Output JSON only.",
            temperature=0.0,
        )
        if isinstance(resp, dict) and isinstance(resp.get("pass"), bool):
            return resp["pass"], str(resp.get("reason", ""))
        return None, f"Unexpected judge payload: {resp!r}"
    except Exception as exc:
        logger.warning("LLM judge failed (%s: %s)", type(exc).__name__, exc)
        return None, f"Judge skipped ({type(exc).__name__})"


def run_retrieval_ablation(
    questions: list[dict[str, Any]],
    *,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider | None = None,
    delay_seconds: float = 0.0,
) -> list[dict[str, Any]]:
    """Benchmark FTS-only, Vector-only, Hybrid RRF, and Hybrid + Gemini Reranker @5."""
    eval_items = [q for q in questions if q.get("expected_source_file")]
    if not eval_items:
        return []

    reranker = GeminiReranker(llm_provider=llm_provider) if llm_provider is not None else None
    modes: list[tuple[str, str, bool]] = [
        ("FTS-only", "fts", False),
        ("Vector-only", "vector", False),
        ("Hybrid (RRF)", "hybrid", False),
        ("Hybrid + Gemini Reranker", "hybrid", True),
    ]

    summary_rows: list[dict[str, Any]] = []
    for label, mode, use_reranker in modes:
        hits = 0
        mrr_sum = 0.0
        for item in eval_items:
            expected_file = item["expected_source_file"]
            chunks = retrieve(
                item["question"],
                top_k=5,
                mode=mode,  # type: ignore[arg-type]
                use_reranker=use_reranker,
                embedding_provider=embedding_provider,
                reranker=reranker if use_reranker else None,
            )
            rank_hit: int | None = None
            for idx, chunk in enumerate(chunks[:5], start=1):
                if chunk.source_file == expected_file:
                    rank_hit = idx
                    break
            if rank_hit is not None:
                hits += 1
                mrr_sum += 1.0 / rank_hit

            if delay_seconds > 0 and mode in ("vector", "hybrid"):
                time.sleep(delay_seconds)

        total = len(eval_items)
        summary_rows.append(
            {
                "method": label,
                "queries": total,
                "hits_at_5": hits,
                "hit_rate_at_5": round((hits / total) * 100.0, 1) if total else 0.0,
                "mrr_at_5": round(mrr_sum / total, 4) if total else 0.0,
            }
        )

    return summary_rows


def evaluate_agent(
    questions: list[dict[str, Any]],
    *,
    llm_provider: LLMProvider,
    use_llm_judge: bool = False,
    routing_only: bool = False,
    delay_seconds: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run end-to-end agent evaluation for routing and correctness."""
    per_question: list[dict[str, Any]] = []

    for idx, q in enumerate(questions):
        if idx > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)

        result = run_agent(q["question"], llm_provider=llm_provider)
        expected_tools = set(q["expected_tools"])
        actual_tools = set(result.tools_used)
        routing_ok = expected_tools == actual_tools

        correctness_ok = routing_ok
        failures: list[str] = []
        judge_pass: bool | None = None
        judge_reason = ""
        gt_rows: list[dict[str, Any]] = []

        if not routing_only:
            category = q["category"]
            facts = q.get("expected_answer_or_facts") or {}

            if category == "sql":
                sql_ok, sql_failures, gt_rows = _check_sql_ground_truth(
                    q.get("expected_sql"), result
                )
                kw_ok, kw_failures = _check_keywords(result.answer, facts)
                correctness_ok = sql_ok and kw_ok
                failures = [*sql_failures, *kw_failures]

            elif category == "document":
                kw_ok, kw_failures = _check_keywords(result.answer, facts)
                correctness_ok = kw_ok
                failures = kw_failures

            elif category == "mixed":
                sql_ok, sql_failures, gt_rows = _check_sql_ground_truth(
                    q.get("expected_sql"), result
                )
                kw_ok, kw_failures = _check_keywords(result.answer, facts)
                det_ok = sql_ok and kw_ok
                failures = [*sql_failures, *kw_failures]
                correctness_ok = det_ok

                if use_llm_judge:
                    judge_pass, judge_reason = _judge_mixed_with_gemini(
                        llm_provider,
                        q["question"],
                        result.answer,
                        gt_rows,
                        facts,
                        q.get("expected_source_file"),
                    )
                    if judge_pass is not None:
                        correctness_ok = det_ok and judge_pass
                        if not judge_pass:
                            failures.append(f"LLM judge failed: {judge_reason}")

        per_question.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected_tools": q["expected_tools"],
                "actual_tools": result.tools_used,
                "routing_ok": routing_ok,
                "correctness_ok": correctness_ok,
                "failures": failures,
                "judge_pass": judge_pass,
                "judge_reason": judge_reason,
                "steps": result.steps,
                "latency_ms": result.total_latency_ms,
                "answer_preview": result.answer[:240],
            }
        )

    categories = ("sql", "document", "mixed")
    routing_summary: list[dict[str, Any]] = []
    correctness_summary: list[dict[str, Any]] = []

    for cat in categories:
        cat_items = [r for r in per_question if r["category"] == cat]
        if not cat_items:
            continue
        r_ok = sum(1 for r in cat_items if r["routing_ok"])
        c_ok = sum(1 for r in cat_items if r["correctness_ok"])
        n = len(cat_items)
        routing_summary.append(
            {
                "category": cat,
                "total": n,
                "passed": r_ok,
                "accuracy": round((r_ok / n) * 100.0, 1),
            }
        )
        correctness_summary.append(
            {
                "category": cat,
                "total": n,
                "passed": c_ok,
                "accuracy": round((c_ok / n) * 100.0, 1),
            }
        )

    total_n = len(per_question)
    total_r = sum(1 for r in per_question if r["routing_ok"])
    total_c = sum(1 for r in per_question if r["correctness_ok"])
    if total_n:
        routing_summary.append(
            {
                "category": "overall",
                "total": total_n,
                "passed": total_r,
                "accuracy": round((total_r / total_n) * 100.0, 1),
            }
        )
        correctness_summary.append(
            {
                "category": "overall",
                "total": total_n,
                "passed": total_c,
                "accuracy": round((total_c / total_n) * 100.0, 1),
            }
        )

    return per_question, {
        "routing": routing_summary,
        "correctness": correctness_summary,
    }


def _print_markdown_tables(
    summaries: dict[str, Any] | None,
    retrieval_rows: list[dict[str, Any]] | None,
    *,
    routing_only: bool,
    use_llm_judge: bool,
) -> None:
    if summaries:
        print("\n### Routing Accuracy")
        print("| Category | Passed | Total | Accuracy |")
        print("|---|---:|---:|---:|")
        for row in summaries["routing"]:
            print(
                f"| {row['category']} | {row['passed']} | {row['total']} | {row['accuracy']:.1f}% |"
            )

        if not routing_only:
            mode_note = "Deterministic + Gemini Judge (mixed)" if use_llm_judge else "Deterministic"
            print(f"\n### Answer Correctness ({mode_note})")
            print("| Category | Passed | Total | Accuracy |")
            print("|---|---:|---:|---:|")
            for row in summaries["correctness"]:
                print(
                    f"| {row['category']} | {row['passed']} | {row['total']} | {row['accuracy']:.1f}% |"
                )

    if retrieval_rows:
        print("\n### Retrieval Hit Rate @5 Ablation")
        print("| Method | Hits @5 | Queries | Hit Rate @5 | MRR @5 |")
        print("|---|---:|---:|---:|---:|")
        for row in retrieval_rows:
            print(
                f"| {row['method']} | {row['hits_at_5']} | {row['queries']} | "
                f"{row['hit_rate_at_5']:.1f}% | {row['mrr_at_5']:.4f} |"
            )


def _select_questions(
    all_questions: list[dict[str, Any]],
    *,
    limit: int | None,
    retrieval_only: bool,
) -> list[dict[str, Any]]:
    """Select questions, preserving category balance when --limit is used."""
    pool = (
        [q for q in all_questions if q.get("expected_source_file")]
        if retrieval_only
        else list(all_questions)
    )
    if limit is None or limit >= len(pool):
        return pool
    if limit <= 0:
        return []
    if retrieval_only:
        return pool[:limit]

    # Interleave categories round-robin so smoke tests cover sql, document, and mixed
    buckets: dict[str, list[dict[str, Any]]] = {"sql": [], "document": [], "mixed": []}
    for q in pool:
        buckets.setdefault(q.get("category", "other"), []).append(q)

    selected: list[dict[str, Any]] = []
    while len(selected) < limit and any(buckets.values()):
        for key in list(buckets.keys()):
            if buckets[key] and len(selected) < limit:
                selected.append(buckets[key].pop(0))
    return selected


def main() -> None:
    """CLI entrypoint for AskBiz evaluation suite."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run AskBiz RAG & Agent evaluations.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run only the 4-mode Retrieval Hit Rate @5 ablation table.",
    )
    parser.add_argument(
        "--routing-only",
        action="store_true",
        help="Run agent routing checks without retrieval ablations or correctness grading.",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Enable optional Gemini LLM-as-judge on mixed questions.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of questions evaluated (useful for free-tier smoke tests).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Optional pause between LLM/embedding calls to respect free-tier RPM limits.",
    )
    args = parser.parse_args()

    settings = get_settings()
    use_judge = bool(args.judge or settings.eval_use_llm_judge)

    all_questions: list[dict[str, Any]] = json.loads(args.questions.read_text(encoding="utf-8"))
    selected_questions = _select_questions(
        all_questions,
        limit=args.limit,
        retrieval_only=args.retrieval_only,
    )

    llm = get_llm_provider(settings)
    cached_emb = _CachedEmbeddingProvider(get_embedding_provider(settings))

    per_question: list[dict[str, Any]] = []
    summaries: dict[str, Any] | None = None
    retrieval_rows: list[dict[str, Any]] = []

    if not args.retrieval_only:
        per_question, summaries = evaluate_agent(
            selected_questions,
            llm_provider=llm,
            use_llm_judge=use_judge,
            routing_only=args.routing_only,
            delay_seconds=args.delay_seconds,
        )

    if not args.routing_only:
        retrieval_rows = run_retrieval_ablation(
            selected_questions,
            embedding_provider=cached_emb,
            llm_provider=llm,
            delay_seconds=args.delay_seconds,
        )

    _print_markdown_tables(
        summaries,
        retrieval_rows,
        routing_only=args.routing_only,
        use_llm_judge=use_judge,
    )

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question_count": len(selected_questions),
        "use_llm_judge": use_judge,
        "summaries": summaries,
        "retrieval_ablation": retrieval_rows,
        "results": per_question,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()
