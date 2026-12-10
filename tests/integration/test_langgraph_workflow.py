"""Integration tests for LangGraph routing, bounded retry, max-step guardrails, and SQL verification."""

import json
import re
from typing import Any

import pytest

from copilot.agent.graph import CopilotAgentRunner
from copilot.agent.verification import verify_mutating_tool_state
from copilot.providers.llm import LLMResponse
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


class _ScriptedWaveReActLLM:
    """Fake live LLM verifying 2-wave ReAct chaining (T1/T2 -> observe -> T3/T4)."""

    def __init__(self, *, infinite_replan: bool = False) -> None:
        self.model_name = "scripted-react-llm"
        self.infinite_replan = infinite_replan
        self.replan_prompts: list[str] = []

    async def embed_texts(self, texts: list[str], *, input_type: str = "query") -> tuple[list[list[float]], int]:
        raise NotImplementedError("Not used by agent runner tests")

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> LLMResponse:
        _ = (temperature, max_tokens)
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]

        if "strict JSON query router" in sys_msg:
            return LLMResponse(
                text=json.dumps(
                    {
                        "route": "mcp_ops",
                        "tools": [
                            {"name": "get_employee", "arguments": {"employee_name": "Rahul Verma"}},
                            {
                                "name": "list_leave_requests",
                                "arguments": {"status": "pending", "department": "engineering"},
                            },
                        ],
                        "has_more_steps": True,
                    }
                ),
                prompt_tokens=40,
                completion_tokens=25,
                model=self.model_name,
            )

        if "ReAct next-step tool planner" in sys_msg:
            self.replan_prompts.append(user_msg)
            if self.infinite_replan:
                return LLMResponse(
                    text=json.dumps(
                        {
                            "tools": [
                                {"name": "get_employee", "arguments": {"employee_name": "Rahul Verma"}}
                            ],
                            "has_more_steps": True,
                        }
                    ),
                    prompt_tokens=30,
                    completion_tokens=20,
                    model=self.model_name,
                )

            # Extract manager name & request_id dynamically from ALREADY EXECUTED TOOLS
            mgr_match = re.search(r'"manager_name":\s*"([^"]+)"', user_msg)
            req_match = re.search(r'"request_id":\s*(\d+)', user_msg)
            manager_name = mgr_match.group(1) if mgr_match else ""
            request_id = int(req_match.group(1)) if req_match else 0
            return LLMResponse(
                text=json.dumps(
                    {
                        "tools": [
                            {
                                "name": "update_leave_status",
                                "arguments": {
                                    "request_id": request_id,
                                    "new_status": "approved",
                                    "reviewed_by": "vikram-mgr",
                                },
                            },
                            {"name": "get_employee", "arguments": {"employee_name": manager_name}},
                        ],
                        "has_more_steps": False,
                    }
                ),
                prompt_tokens=50,
                completion_tokens=35,
                model=self.model_name,
            )

        return LLMResponse(
            text="Rahul Verma's request #102 was approved and manager Vikram Rao's record was checked.",
            prompt_tokens=60,
            completion_tokens=20,
            model=self.model_name,
        )


@pytest.mark.asyncio
async def test_wave_react_chains_dependent_tools_across_waves(copilot_app: Any) -> None:
    container = copilot_app.state.container
    live_settings = container.settings.model_copy(
        update={
            "llm_provider": "openai",
            "openai_api_key": "test-key",
            "agent_max_steps": 12,
            "agent_max_replan_rounds": 3,
        }
    )
    scripted_llm = _ScriptedWaveReActLLM()
    runner = CopilotAgentRunner(
        settings=live_settings,
        llm=scripted_llm,  # type: ignore[arg-type]
        retriever=container.retriever,
        mcp_client=container.mcp_client,
        ops_repo=container.ops_repo,
    )

    state = await runner.run(
        request_id="wave-1",
        session_id="s-wave",
        query="Approve Rahul Verma's pending leave request and check his manager's record",
    )

    assert len(scripted_llm.replan_prompts) == 1
    assert "Vikram Rao" in scripted_llm.replan_prompts[0]
    assert "102" in scripted_llm.replan_prompts[0]

    assert [tc.tool_name for tc in state["tool_calls"]] == [
        "get_employee",
        "list_leave_requests",
        "update_leave_status",
        "get_employee",
    ]
    assert all(tc.success for tc in state["tool_calls"])
    assert state["tool_calls"][2].arguments["request_id"] == 102
    assert state["tool_calls"][3].arguments["employee_name"] == "Vikram Rao"
    assert state["replan_round"] == 1
    assert len(state["state_verifications"]) == 1
    assert state["state_verifications"][0].passed is True


@pytest.mark.asyncio
async def test_wave_react_respects_max_replan_rounds_guardrail(copilot_app: Any) -> None:
    container = copilot_app.state.container
    live_settings = container.settings.model_copy(
        update={
            "llm_provider": "openai",
            "openai_api_key": "test-key",
            "agent_max_steps": 12,
            "agent_max_replan_rounds": 2,
        }
    )
    scripted_llm = _ScriptedWaveReActLLM(infinite_replan=True)
    runner = CopilotAgentRunner(
        settings=live_settings,
        llm=scripted_llm,  # type: ignore[arg-type]
        retriever=container.retriever,
        mcp_client=container.mcp_client,
        ops_repo=container.ops_repo,
    )

    state = await runner.run(
        request_id="wave-cap",
        session_id="s-wave-cap",
        query="Look up Rahul Verma repeatedly",
    )

    assert state["replan_round"] == 2
    assert len(state["tool_calls"]) == 4


