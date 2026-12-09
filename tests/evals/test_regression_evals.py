"""Automated pytest regression evaluation gate (Recall@K, Faithfulness, Tool Accuracy)."""

import pytest
from evals.runner import run_evaluation_suite


@pytest.mark.asyncio
async def test_automated_regression_eval_suite_passes_thresholds() -> None:
    report = await run_evaluation_suite()

    assert report.retrieval.recall_at_k >= 0.80, f"Low Recall@K: {report}"
    assert report.avg_faithfulness >= 0.85, f"Low Faithfulness: {report}"
    assert report.abstention_accuracy == 1.0, f"Abstention failed: {report}"
    assert report.tool_metrics.route_accuracy >= 0.90, f"Low route accuracy: {report}"
    assert report.tool_metrics.tool_call_accuracy >= 0.90, f"Low tool accuracy: {report}"
    assert report.tool_metrics.state_verification_accuracy == 1.0, f"State verification failed: {report}"
    assert report.overall_passed is True
