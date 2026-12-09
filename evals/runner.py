"""Automated regression evaluation harness: Recall@K, Faithfulness Judge, and Tool Accuracy."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from copilot.api.app import create_app
from copilot.config import Settings
from copilot.schemas.chat import ABSTENTION_TEXT, Citation
from copilot.schemas.evals import (
    EvalCase,
    EvalCaseOutcome,
    EvalReport,
    FaithfulnessJudgeResult,
    RetrievalEvalMetrics,
    ToolAccuracyMetrics,
)


async def judge_faithfulness(
    *,
    case: EvalCase,
    answer: str,
    abstained: bool,
    citations: list[Citation],
    retrieved_text: str,
    tool_summary: str,
    container,
) -> FaithfulnessJudgeResult:
    """Evaluate answer faithfulness using LLM-as-a-Judge (live OpenAI or deterministic offline judge)."""
    if case.expect_abstention:
        abstention_ok = abstained and answer.strip().lower() == ABSTENTION_TEXT
        return FaithfulnessJudgeResult(
            case_id=case.id,
            faithful=abstention_ok,
            score=1.0 if abstention_ok else 0.0,
            citation_valid=True,
            abstention_correct=abstention_ok,
            reasoning="Verified strict abstention phrase" if abstention_ok else f"Failed to abstain: {answer}",
        )

    if container.settings.eval_use_live_llm and container.settings.is_live_llm:
        judge_prompt = (
            "You are a strict RAG/Agent Faithfulness Judge.\n"
            "Given CONTEXT, TOOLS, QUESTION, and ANSWER, verify:\n"
            "1) Every factual claim in ANSWER is directly supported by CONTEXT or TOOLS.\n"
            "2) Every documentation claim has a valid [source:page] citation.\n"
            'Return strict JSON: {"faithful": true/false, "score": 0.0-1.0, "reasoning": "..."}\n\n'
            f"QUESTION: {case.query}\n\nCONTEXT:\n{retrieved_text}\n\n"
            f"TOOLS:\n{tool_summary}\n\nANSWER:\n{answer}"
        )
        try:
            resp = await container.llm.generate(
                [
                    {"role": "system", "content": "You evaluate RAG faithfulness strictly."},
                    {"role": "user", "content": judge_prompt},
                ],
                temperature=0.0,
                max_tokens=200,
            )
            json_match = re.search(r"\{.*\}", resp.text, flags=re.DOTALL)
            parsed = json.loads(json_match.group(0)) if json_match else {}
            score = float(parsed.get("score", 0.0))
            faithful = bool(parsed.get("faithful", score >= 0.8))
            return FaithfulnessJudgeResult(
                case_id=case.id,
                faithful=faithful,
                score=round(score, 3),
                citation_valid=len(citations) > 0 or case.category == "mcp_read" or case.category == "mcp_write",
                abstention_correct=not abstained,
                reasoning=str(parsed.get("reasoning", "")),
            )
        except Exception:
            pass

    # Deterministic offline faithfulness judge
    lower_ans = answer.lower()
    citation_valid = (
        True
        if case.category in ("mcp_read", "mcp_write")
        else len(citations) > 0 and all(c.tag in answer for c in citations)
    )
    keyword_hits = sum(1 for kw in case.expected_keywords if kw.lower() in lower_ans)
    kw_ratio = keyword_hits / max(1, len(case.expected_keywords))
    abstention_ok = not abstained
    score = (0.5 if citation_valid else 0.0) + (0.3 * kw_ratio) + (0.2 if abstention_ok else 0.0)
    return FaithfulnessJudgeResult(
        case_id=case.id,
        faithful=score >= 0.75 and citation_valid and abstention_ok,
        score=round(score, 3),
        citation_valid=citation_valid,
        abstention_correct=abstention_ok,
        reasoning=f"citation_valid={citation_valid}, keyword_ratio={kw_ratio:.2f}",
    )


async def run_evaluation_suite(
    *,
    dataset_path: Path | None = None,
    settings: Settings | None = None,
) -> EvalReport:
    """Execute full regression evals (Recall@K, Faithfulness, Abstention, Tool Accuracy)."""
    ds_path = dataset_path or Path(__file__).resolve().parent / "dataset.json"
    cases = [EvalCase.model_validate(item) for item in json.loads(ds_path.read_text(encoding="utf-8"))]

    eval_settings = settings or Settings(
        _env_file=None,
        app_env="test",
        database_backend="memory",
        redis_enabled=False,
        llm_provider="mock",
        reranker_backend="heuristic",
    )
    app = create_app(eval_settings, auto_seed_docs=False)
    container = app.state.container
    await container.startup(auto_seed_docs=False)
    fixtures_docs = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "docs"
    await container.ingestion.ingest_directory(fixtures_docs)

    k = eval_settings.rerank_top_k
    retrieval_recalls: list[float] = []
    retrieval_mrrs: list[float] = []
    faithfulness_scores: list[float] = []
    abstention_checks: list[bool] = []
    route_checks: list[bool] = []
    tool_acc_scores: list[float] = []
    state_ver_checks: list[bool] = []
    outcomes: list[EvalCaseOutcome] = []

    try:
        for case in cases:
            state = await container.agent.run(
                request_id=f"eval-{uuid.uuid4().hex[:8]}",
                session_id="eval-suite",
                query=case.query,
                metadata_filters=case.metadata_filters,
                top_k=k,
            )

            route_pred = state.get("route", "rag")
            route_ok = route_pred == case.expected_route
            route_checks.append(route_ok)

            chunks = state.get("retrieved_chunks", [])
            recall_val: float | None = None
            if case.expected_citations:
                retrieved_pairs = [(c.source, c.page) for c in chunks[:k]]
                hits = 0
                first_rank: int | None = None
                for exp in case.expected_citations:
                    for rank_idx, (src, pg) in enumerate(retrieved_pairs, start=1):
                        if src == exp.source and (exp.page is None or pg == exp.page):
                            hits += 1
                            if first_rank is None or rank_idx < first_rank:
                                first_rank = rank_idx
                            break
                recall_val = hits / len(case.expected_citations)
                retrieval_recalls.append(recall_val)
                retrieval_mrrs.append(1.0 / first_rank if first_rank else 0.0)

            tool_calls = state.get("tool_calls", [])
            verifications = state.get("state_verifications", [])
            tool_acc_val: float | None = None
            state_verified_val: bool | None = None

            if case.expected_tools:
                called_names = [tc.tool_name for tc in tool_calls if tc.success]
                matched_tools = sum(1 for t in case.expected_tools if t in called_names)
                args_match = True
                if case.expected_tool_args_subset and tool_calls:
                    first_args = tool_calls[0].arguments
                    for ak, av in case.expected_tool_args_subset.items():
                        if first_args.get(ak) != av:
                            args_match = False
                tool_acc_val = (matched_tools / len(case.expected_tools)) * (1.0 if args_match else 0.5)
                tool_acc_scores.append(tool_acc_val)

            if case.expect_state_verification_pass:
                state_verified_val = bool(verifications) and all(v.passed for v in verifications)
                state_ver_checks.append(state_verified_val)

            retrieved_text = "\n".join(f"[{c.source}:{c.page}] {c.content}" for c in chunks)
            tool_summary = "\n".join(
                f"{tc.tool_name}({tc.arguments}) -> {tc.data}" for tc in tool_calls
            )
            judge = await judge_faithfulness(
                case=case,
                answer=state.get("answer", ""),
                abstained=state.get("abstained", False),
                citations=state.get("citations", []),
                retrieved_text=retrieved_text,
                tool_summary=tool_summary,
                container=container,
            )
            faithfulness_scores.append(judge.score)
            if case.expect_abstention:
                abstention_checks.append(judge.abstention_correct)

            case_passed = (
                route_ok
                and judge.faithful
                and (recall_val is None or recall_val >= 1.0)
                and (tool_acc_val is None or tool_acc_val >= 1.0)
                and (state_verified_val is None or state_verified_val)
            )
            outcomes.append(
                EvalCaseOutcome(
                    case_id=case.id,
                    category=case.category,
                    passed=case_passed,
                    route_predicted=route_pred,
                    route_expected=case.expected_route,
                    recall_at_k=recall_val,
                    faithfulness_score=judge.score,
                    citation_valid=judge.citation_valid,
                    tool_accuracy=tool_acc_val,
                    state_verified=state_verified_val,
                    details=judge.reasoning,
                )
            )
    finally:
        await container.shutdown()

    avg_recall = round(sum(retrieval_recalls) / max(1, len(retrieval_recalls)), 4)
    avg_mrr = round(sum(retrieval_mrrs) / max(1, len(retrieval_mrrs)), 4)
    avg_faith = round(sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 4)
    abs_acc = round(
        sum(1 for x in abstention_checks if x) / max(1, len(abstention_checks)), 4
    )
    route_acc = round(sum(1 for x in route_checks if x) / max(1, len(route_checks)), 4)
    tool_acc = round(sum(tool_acc_scores) / max(1, len(tool_acc_scores)), 4)
    state_acc = round(
        sum(1 for x in state_ver_checks if x) / max(1, len(state_ver_checks)), 4
    )

    overall = (
        avg_recall >= eval_settings.eval_min_recall_at_k
        and avg_faith >= eval_settings.eval_min_faithfulness
        and tool_acc >= eval_settings.eval_min_tool_accuracy
        and abs_acc >= 1.0
        and state_acc >= 1.0
    )

    return EvalReport(
        retrieval=RetrievalEvalMetrics(
            cases_evaluated=len(retrieval_recalls),
            k=k,
            recall_at_k=avg_recall,
            mrr=avg_mrr,
        ),
        avg_faithfulness=avg_faith,
        abstention_accuracy=abs_acc,
        tool_metrics=ToolAccuracyMetrics(
            cases_evaluated=len(tool_acc_scores),
            route_accuracy=route_acc,
            tool_call_accuracy=tool_acc,
            state_verification_accuracy=state_acc,
        ),
        overall_passed=overall,
        cases=outcomes,
    )

