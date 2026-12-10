"""Stateful LangGraph StateGraph assembly with conditional routing and bounded retry guardrails."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from langgraph.graph import END, START, StateGraph

from copilot.agent.nodes import AgentNodes
from copilot.agent.state import AgentState
from copilot.config import Settings
from copilot.db.repositories import OpsRepository
from copilot.mcp_server.client import StreamableHTTPMCPClient
from copilot.providers.llm import LLMProvider
from copilot.retrieval.hybrid_retriever import HybridRetriever


def _route_after_classifier(state: AgentState) -> str:
    route = state.get("route", "rag")
    if route in ("rag", "hybrid"):
        return "retrieve_rag"
    if state.get("planned_tools"):
        return "execute_mcp_tools"
    return "synthesize_answer"


def _route_after_rag(state: AgentState) -> str:
    if (
        state.get("route") == "hybrid"
        and state.get("planned_tools")
        and state.get("step_count", 0) < state.get("max_steps", 12)
    ):
        return "execute_mcp_tools"
    return "synthesize_answer"


def _route_after_tool_batch(state: AgentState, *, allow_replan: bool) -> str:
    """Route to next tool, Wave-Based ReAct replanning, or final synthesis."""
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 12)
    if step_count >= max_steps:
        return "synthesize_answer"
    if state.get("pending_tool_idx", 0) < len(state.get("planned_tools", [])):
        return "execute_mcp_tools"
    if (
        allow_replan
        and state.get("needs_more_planning", False)
        and state.get("replan_round", 0) < state.get("max_replan_rounds", 3)
    ):
        return "plan_next_tools"
    return "synthesize_answer"


def _route_after_mcp(state: AgentState, *, allow_replan: bool = False) -> str:
    last_call = state.get("last_tool_call")
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 12)

    if state.get("needs_tool_retry") and step_count < max_steps:
        return "execute_mcp_tools"

    if (
        last_call
        and last_call.mutating
        and state.get("enable_sql_state_verification", True)
        and step_count < max_steps
    ):
        return "verify_sql_state"

    return _route_after_tool_batch(state, allow_replan=allow_replan)


def _route_after_verification(state: AgentState, *, allow_replan: bool = False) -> str:
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 12)
    if step_count >= max_steps:
        return "synthesize_answer"
    if state.get("needs_tool_retry"):
        return "execute_mcp_tools"
    return _route_after_tool_batch(state, allow_replan=allow_replan)


def _route_after_replan(state: AgentState) -> str:
    if (
        state.get("planned_tools")
        and state.get("step_count", 0) < state.get("max_steps", 12)
    ):
        return "execute_mcp_tools"
    return "synthesize_answer"


def build_copilot_graph(nodes: AgentNodes):
    """Compile the stateful LangGraph workflow."""
    builder = StateGraph(AgentState)
    allow_replan = nodes.settings.is_live_llm

    builder.add_node("rewrite_query", nodes.rewrite_query)
    builder.add_node("route_query", nodes.route_query)
    builder.add_node("retrieve_rag", nodes.retrieve_rag)
    builder.add_node("execute_mcp_tools", nodes.execute_mcp_tools)
    builder.add_node("verify_sql_state", nodes.verify_sql_state)
    builder.add_node("plan_next_tools", nodes.plan_next_tools)
    builder.add_node("synthesize_answer", nodes.synthesize_answer)
    builder.add_node("citation_guardrail", nodes.citation_guardrail)

    builder.add_edge(START, "rewrite_query")
    builder.add_edge("rewrite_query", "route_query")
    builder.add_conditional_edges(
        "route_query",
        _route_after_classifier,
        {
            "retrieve_rag": "retrieve_rag",
            "execute_mcp_tools": "execute_mcp_tools",
            "synthesize_answer": "synthesize_answer",
        },
    )
    builder.add_conditional_edges(
        "retrieve_rag",
        _route_after_rag,
        {
            "execute_mcp_tools": "execute_mcp_tools",
            "synthesize_answer": "synthesize_answer",
        },
    )
    builder.add_conditional_edges(
        "execute_mcp_tools",
        lambda state: _route_after_mcp(state, allow_replan=allow_replan),
        {
            "execute_mcp_tools": "execute_mcp_tools",
            "verify_sql_state": "verify_sql_state",
            "plan_next_tools": "plan_next_tools",
            "synthesize_answer": "synthesize_answer",
        },
    )
    builder.add_conditional_edges(
        "verify_sql_state",
        lambda state: _route_after_verification(state, allow_replan=allow_replan),
        {
            "execute_mcp_tools": "execute_mcp_tools",
            "plan_next_tools": "plan_next_tools",
            "synthesize_answer": "synthesize_answer",
        },
    )
    builder.add_conditional_edges(
        "plan_next_tools",
        _route_after_replan,
        {
            "execute_mcp_tools": "execute_mcp_tools",
            "synthesize_answer": "synthesize_answer",
        },
    )
    builder.add_edge("synthesize_answer", "citation_guardrail")
    builder.add_edge("citation_guardrail", END)

    return builder.compile()


class CopilotAgentRunner:
    """High-level runner invoking or streaming the compiled LangGraph StateGraph."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMProvider,
        retriever: HybridRetriever,
        mcp_client: StreamableHTTPMCPClient,
        ops_repo: OpsRepository,
    ) -> None:
        self.settings = settings
        self.nodes = AgentNodes(
            settings=settings,
            llm=llm,
            retriever=retriever,
            mcp_client=mcp_client,
            ops_repo=ops_repo,
        )
        self.graph = build_copilot_graph(self.nodes)

    def _initial_state(
        self,
        *,
        request_id: str,
        session_id: str,
        query: str,
        chat_history: list[dict[str, str]] | None = None,
        metadata_filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        defer_llm_generation: bool = False,
    ) -> AgentState:
        return {
            "request_id": request_id,
            "session_id": session_id,
            "query": query,
            "effective_query": query,
            "chat_history": chat_history or [],
            "metadata_filters": metadata_filters or {},
            "top_k": top_k or self.settings.rerank_top_k,
            "max_steps": self.settings.agent_max_steps,
            "max_retries": self.settings.agent_max_retries,
            "max_replan_rounds": self.settings.agent_max_replan_rounds,
            "enable_sql_state_verification": self.settings.enable_sql_state_verification,
            "defer_llm_generation": defer_llm_generation,
            "step_count": 0,
            "retry_count": 0,
            "replan_round": 0,
            "needs_more_planning": False,
            "steps": [],
            "retrieved_chunks": [],
            "retrieval_confident": False,
            "top_rerank_score": 0.0,
            "tool_calls": [],
            "state_verifications": [],
            "citations": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "embedding_tokens": 0,
            "retrieval_ms": 0.0,
            "rerank_ms": 0.0,
            "mcp_ms": 0.0,
            "verification_ms": 0.0,
            "llm_ms": 0.0,
        }

    async def run(
        self,
        *,
        request_id: str,
        session_id: str,
        query: str,
        chat_history: list[dict[str, str]] | None = None,
        metadata_filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> AgentState:
        initial = self._initial_state(
            request_id=request_id,
            session_id=session_id,
            query=query,
            chat_history=chat_history,
            metadata_filters=metadata_filters,
            top_k=top_k,
        )
        return await self.graph.ainvoke(initial)

    async def stream_updates(
        self,
        *,
        request_id: str,
        session_id: str,
        query: str,
        chat_history: list[dict[str, str]] | None = None,
        metadata_filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        defer_llm_generation: bool = False,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield `(node_name, node_state_delta)` as each LangGraph node finishes."""
        initial = self._initial_state(
            request_id=request_id,
            session_id=session_id,
            query=query,
            chat_history=chat_history,
            metadata_filters=metadata_filters,
            top_k=top_k,
            defer_llm_generation=defer_llm_generation,
        )
        async for update in self.graph.astream(initial, stream_mode="updates"):
            for node_name, delta in update.items():
                yield node_name, delta

