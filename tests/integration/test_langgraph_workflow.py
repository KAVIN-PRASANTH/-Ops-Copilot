"""Integration tests for LangGraph routing, bounded retry, max-step guardrails, and SQL verification."""

from typing import Any

import pytest

from copilot.agent.verification import verify_mutating_tool_state
from copilot.schemas.mcp import MCPToolCallResult


@pytest.mark.asyncio
async def test_langgraph_hybrid_routing_and_sql_state_verification(copilot_app: Any) -> None:
    container = copilot_app.state.container

    # Mutating workflow triggers POST /mcp call + independent SQL read-back verification
    state = await container.agent.run(
        request_id="lg-1",
        session_id="s-lg",
        query="Approve leave request #101 reviewed by ananya-mgr",
    )
    assert state["route"] == "mcp_ops"
    assert len(state["tool_calls"]) == 1
    assert state["tool_calls"][0].tool_name == "update_leave_status"
    assert len(state["state_verifications"]) == 1
    assert state["state_verifications"][0].passed is True
    assert state["state_verifications"][0].actual_state["status"] == "approved"

    # Approving 3-day annual leave request #101 also deducted Priya's annual balance (14 -> 11)
    priya = await container.ops_repo.get_employee(employee_id=1)
    assert priya is not None and priya["annual_leave_balance"] == 11

    # Audit log recorded the state transition
    audits = await container.ops_repo.list_audit_log(entity_id="101")
    assert len(audits) >= 1
    assert audits[0]["new_state"]["status"] == "approved"


@pytest.mark.asyncio
async def test_langgraph_bounded_retry_recovers_from_transient_mcp_failure(
    copilot_app: Any,
) -> None:
    container = copilot_app.state.container
    original_call = container.mcp_client.call_tool
    attempts = {"count": 0}

    async def flaky_call(tool_name: str, arguments: dict, *, stream: bool = True) -> MCPToolCallResult:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return MCPToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                success=False,
                error="Transient HTTP 503",
            )
        return await original_call(tool_name, arguments, stream=stream)

    container.mcp_client.call_tool = flaky_call
    try:
        state = await container.agent.run(
            request_id="lg-retry",
            session_id="s-retry",
            query="Check leave request #102 details",
        )
        assert attempts["count"] == 2
        assert state["retry_count"] == 1
        assert any(tc.success for tc in state["tool_calls"])
    finally:
        container.mcp_client.call_tool = original_call


@pytest.mark.asyncio
async def test_langgraph_max_steps_guardrail_halts_infinite_failures(copilot_app: Any) -> None:
    container = copilot_app.state.container
    original_call = container.mcp_client.call_tool

    async def always_fail(tool_name: str, arguments: dict, *, stream: bool = True) -> MCPToolCallResult:
        _ = stream
        return MCPToolCallResult(
            tool_name=tool_name,
            arguments=arguments,
            success=False,
            error="Persistent DB timeout",
        )

    container.mcp_client.call_tool = always_fail
    try:
        state = await container.agent.run(
            request_id="lg-halt",
            session_id="s-halt",
            query="Check leave request #101 details",
        )
        assert state["retry_count"] <= container.settings.agent_max_retries
        assert state["step_count"] <= container.settings.agent_max_steps + 2
    finally:
        container.mcp_client.call_tool = original_call


@pytest.mark.asyncio
async def test_sql_state_verification_detects_mismatched_db_state(copilot_app: Any) -> None:
    container = copilot_app.state.container
    fake_result = MCPToolCallResult(
        tool_name="update_leave_status",
        arguments={"request_id": 101, "new_status": "approved"},
        success=True,
        mutating=True,
        expected_post_state={
            "entity_type": "leave_request",
            "entity_id": 101,
            "expected": {"status": "approved"},
        },
    )
    # Leave request 101 in DB is currently "pending", NOT "approved"
    ver = await verify_mutating_tool_state(container.ops_repo, fake_result)
    assert ver.passed is False
    assert "assertion failed" in ver.assertion_message.lower()


@pytest.mark.asyncio
async def test_multi_turn_first_person_sick_leave_flow(copilot_app: Any) -> None:
    container = copilot_app.state.container
    history = [
        {"role": "user", "content": "Show Priya Sharma leave balance"},
        {"role": "assistant", "content": "Hi Priya! Annual leave: 14 days, Sick leave: 8 days."},
    ]

    # Turn 2: first-person sick leave inquiry checks employee balance + leave policy
    turn2 = await container.agent.run(
        request_id="lg-sick-2",
        session_id="s-priya",
        query="i want to take leave , i am not feeling well",
        chat_history=history,
    )
    assert turn2["route"] == "hybrid"
    assert any(
        tc.tool_name == "get_employee" and tc.arguments.get("employee_name") == "Priya Sharma"
        for tc in turn2["tool_calls"]
    )

    history.extend(
        [
            {"role": "user", "content": "i want to take leave , i am not feeling well"},
            {"role": "assistant", "content": turn2["answer"]},
        ]
    )

    # Turn 3: command "apply leave by your self" creates verified sick leave for Priya
    turn3 = await container.agent.run(
        request_id="lg-sick-3",
        session_id="s-priya",
        query="apply leave by your self",
        chat_history=history,
    )
    assert turn3["route"] == "mcp_ops"
    assert turn3["tool_calls"][0].tool_name == "create_leave_request"
    assert turn3["tool_calls"][0].arguments["employee_id"] == 1
    assert turn3["tool_calls"][0].arguments["leave_type"] == "sick"
    assert turn3["state_verifications"][0].passed is True

