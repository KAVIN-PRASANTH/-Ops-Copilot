"""Modular LangGraph nodes for routing, Hybrid RAG, Streamable HTTP MCP, verification, and synthesis."""

from __future__ import annotations

import json
import re
import time
from datetime import date
from typing import Any, Literal

from copilot.agent.state import AgentState
from copilot.agent.verification import validate_and_extract_citations, verify_mutating_tool_state
from copilot.config import Settings
from copilot.db.repositories import OpsRepository
from copilot.mcp_server.client import StreamableHTTPMCPClient
from copilot.providers.llm import LLMProvider
from copilot.retrieval.hybrid_retriever import HybridRetriever
from copilot.schemas.chat import ABSTENTION_TEXT
from copilot.schemas.ingestion import DocumentChunk
from copilot.schemas.mcp import MCPToolCallResult

_KNOWN_DEPARTMENTS = ("engineering", "finance", "sales", "analytics", "hr")
_KNOWN_LEAVE_TYPES = ("annual", "sick", "wfh", "parental")
_EMPLOYEE_NAME_TO_ID = {
    "priya sharma": ("Priya Sharma", 1),
    "priya": ("Priya Sharma", 1),
    "rahul verma": ("Rahul Verma", 2),
    "rahul": ("Rahul Verma", 2),
    "ananya nair": ("Ananya Nair", 3),
    "ananya": ("Ananya Nair", 3),
    "vikram rao": ("Vikram Rao", 4),
    "vikram": ("Vikram Rao", 4),
}
_REQUEST_ID_RE = re.compile(r"(?:request|leave)\s*#?(\d+)|#(\d+)", re.IGNORECASE)
_EMP_ID_RE = re.compile(r"employee\s*#?(\d+)", re.IGNORECASE)
_DAYS_RE = re.compile(r"(\d+)\s*[- ]?day", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_REVIEWER_RE = re.compile(r"(?:reviewed\s+by|reviewer|approved\s+by)\s+([a-z0-9\-_]+)", re.IGNORECASE)


def _extract_department(query: str) -> str | None:
    lower = query.lower()
    for dept in _KNOWN_DEPARTMENTS:
        if dept in lower:
            return dept
    return None


def _extract_leave_type(query: str) -> str | None:
    cleaned = re.sub(r"\[[^\]]+\]", " ", query).lower()
    if any(
        kw in cleaned
        for kw in ("sick", "not feeling well", "unwell", "fever", "ill", "medical")
    ):
        return "sick"
    if re.search(r"\b(wfh|work from home|remote)\b", cleaned):
        return "wfh"
    for lt in _KNOWN_LEAVE_TYPES:
        if re.search(rf"\b{lt}\b", cleaned):
            return lt
    return None


def _extract_employee(query: str) -> tuple[str | None, int | None]:
    lower = query.lower()
    for key, (canon_name, emp_id) in _EMPLOYEE_NAME_TO_ID.items():
        if re.search(rf"\b{re.escape(key)}\b", lower):
            return canon_name, emp_id
    emp_id_match = _EMP_ID_RE.search(query)
    if emp_id_match:
        return None, int(emp_id_match.group(1))
    return None, None


def _infer_context_from_history(
    query: str,
    chat_history: list[dict[str, str]] | None,
) -> tuple[str | None, int | None, str | None, str]:
    """Recover active employee and leave type from recent turns when omitted in follow-ups."""
    emp_name, emp_id = _extract_employee(query)
    leave_type = _extract_leave_type(query)
    reason_text = query.strip()

    if chat_history:
        recent = list(reversed(chat_history[-6:]))
        # Prefer explicit user statements for leave_type & reason before assistant text
        user_first = [m for m in recent if m.get("role") == "user"] + [
            m for m in recent if m.get("role") != "user"
        ]
        for msg in recent:
            content = str(msg.get("content", ""))
            if emp_name is None and emp_id is None:
                hist_name, hist_id = _extract_employee(content)
                if hist_name or hist_id:
                    emp_name, emp_id = hist_name, hist_id
                    break
        for msg in user_first:
            content = str(msg.get("content", ""))
            if leave_type is None:
                hist_lt = _extract_leave_type(content)
                if hist_lt:
                    leave_type = hist_lt
                    if msg.get("role") == "user" and len(content.strip()) > 3:
                        reason_text = content.strip()
                    break
    return emp_name, emp_id, leave_type, reason_text


def _heuristic_route_and_plan(
    query: str,
    chat_history: list[dict[str, str]] | None = None,
) -> tuple[Literal["rag", "mcp_ops", "hybrid"], list[dict[str, Any]]]:
    """Deterministic query router & HR SQL tool planner (used in mock mode and as fallback)."""
    lower = query.lower()
    department = _extract_department(query)
    emp_name, emp_id, leave_type, reason_text = _infer_context_from_history(query, chat_history)
    req_match = _REQUEST_ID_RE.search(query)
    request_id = int(req_match.group(1) or req_match.group(2)) if req_match else None
    is_emp_id_only = bool(_EMP_ID_RE.search(query)) and "request" not in lower and "leave" not in lower

    planned_tools: list[dict[str, Any]] = []

    # 1. Detect write/mutating HR operational intents
    wants_create_leave = request_id is None and (
        bool(re.search(r"\b(create|submit|apply)\b.{0,30}\b(leave|wfh)\b", lower))
        or any(kw in lower for kw in ("apply it", "submit it", "request leave for"))
    )

    if wants_create_leave:
        days_match = _DAYS_RE.search(query)
        date_match = _DATE_RE.search(query)
        default_days = 1 if (leave_type == "sick" or "not feeling well" in reason_text.lower()) else 2
        planned_tools.append(
            {
                "name": "create_leave_request",
                "arguments": {
                    "employee_id": emp_id or 1,
                    "leave_type": leave_type or "annual",
                    "days_requested": int(days_match.group(1)) if days_match else default_days,
                    "start_date": date_match.group(1) if date_match else date.today().isoformat(),
                    "reason": reason_text[:300],
                },
            }
        )
    elif request_id is not None and not is_emp_id_only and any(
        kw in lower
        for kw in (
            "approve",
            "reject",
            "deny",
            "cancel",
            "update leave",
            "update request",
            "set leave",
            "mark leave",
        )
    ):
        new_status = "pending"
        if "approv" in lower:
            new_status = "approved"
        elif "reject" in lower or "deny" in lower:
            new_status = "rejected"
        elif "cancel" in lower:
            new_status = "cancelled"
        rev_match = _REVIEWER_RE.search(query)
        reviewed_by = rev_match.group(1) if rev_match else ""
        planned_tools.append(
            {
                "name": "update_leave_status",
                "arguments": {
                    "request_id": request_id,
                    "new_status": new_status,
                    "reviewed_by": reviewed_by,
                    "reviewer_note": f"Updated via copilot: {query[:160]}",
                },
            }
        )

    # 2. Detect read operational tool intents
    has_write = any(
        t["name"] in {"create_leave_request", "update_leave_status"}
        for t in planned_tools
    )
    if not has_write:
        if request_id is not None and not is_emp_id_only:
            planned_tools.append(
                {"name": "get_leave_request", "arguments": {"request_id": request_id}}
            )
        elif any(
            kw in lower
            for kw in (
                "list leave",
                "pending leave",
                "approved leave",
                "rejected leave",
                "show leave request",
                "leave requests",
            )
        ):
            args: dict[str, Any] = {"limit": 10}
            for st in ("pending", "approved", "rejected", "cancelled"):
                if st in lower:
                    args["status"] = st
                    break
            if department:
                args["department"] = department
            if leave_type:
                args["leave_type"] = leave_type
            planned_tools.append({"name": "list_leave_requests", "arguments": args})
        elif emp_name is not None or is_emp_id_only:
            get_args: dict[str, Any] = {}
            if is_emp_id_only and emp_id is not None:
                get_args["employee_id"] = emp_id
            elif emp_name is not None:
                get_args["employee_name"] = emp_name
            planned_tools.append({"name": "get_employee", "arguments": get_args})
        elif any(
            kw in lower
            for kw in ("list employee", "list all employee", "show employee", "show all employee", "all employees")
        ):
            emp_args: dict[str, Any] = {"limit": 20}
            if department:
                emp_args["department"] = department
            if "intern" in lower:
                emp_args["employment_type"] = "intern"
            elif "contractor" in lower:
                emp_args["employment_type"] = "contractor"
            elif "full_time" in lower or "full-time" in lower:
                emp_args["employment_type"] = "full_time"
            planned_tools.append({"name": "list_employees", "arguments": emp_args})

    # 3. Determine whether knowledge base docs are also needed (hybrid vs pure mcp_ops vs pure rag)
    wants_docs = any(
        kw in lower
        for kw in (
            "handbook",
            "policy",
            "policies",
            "rule",
            "rules",
            "guide",
            "document",
            "docs",
            "eligible",
            "eligibility",
            "certificate",
            "approval",
            "carryover",
            "carry forward",
            "carry-forward",
            "according to",
            "reimburse",
            "reimbursement",
            "stipend",
            "probation",
        )
    ) or (not has_write and any(kw in lower for kw in ("take leave", "not feeling well")))

    if planned_tools and wants_docs:
        return "hybrid", planned_tools
    if planned_tools:
        return "mcp_ops", planned_tools
    return "rag", []


def _format_tool_descriptions(tool_defs: list[Any]) -> str:
    return "\n".join(
        f"- {t.name}: {t.description} schema={json.dumps(t.inputSchema)}"
        for t in tool_defs
    )


def _parse_json_object(text: str) -> dict[str, Any]:
    json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not json_match:
        return {}
    try:
        parsed = json.loads(json_match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _filter_valid_tools(raw_tools: Any, valid_names: set[str]) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or name not in valid_names:
            continue
        args = item.get("arguments")
        cleaned.append(
            {"name": name, "arguments": dict(args) if isinstance(args, dict) else {}}
        )
    return cleaned


def _format_tool_calls_summary(
    tool_calls: list[MCPToolCallResult],
    verifications: list | None = None,
) -> str:
    lines: list[str] = []
    for tc in tool_calls:
        status_label = "OK" if tc.success else f"ERROR: {tc.error}"
        lines.append(
            f"- {tc.tool_name}({json.dumps(tc.arguments)}) -> {status_label}: {json.dumps(tc.data)}"
        )
    for ver in verifications or []:
        lines.append(
            f"- SQL_STATE_VERIFICATION[{ver.tool_name}]: passed={ver.passed} | {ver.assertion_message}"
        )
    return "\n".join(lines) if lines else "None"


def build_rag_synthesis_messages(
    *,
    query: str,
    chunks: list[DocumentChunk],
    tool_calls: list[MCPToolCallResult],
    verifications: list,
    chat_history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construct strict grounding prompt enforcing [source:page] inline citations."""
    history_lines: list[str] = []
    if chat_history:
        for msg in chat_history[-6:]:
            role_label = "User" if msg.get("role") == "user" else "Assistant"
            history_lines.append(f"{role_label}: {str(msg.get('content', ''))[:400]}")
    history_block = "\n".join(history_lines)

    evidence_lines = [
        f"[{c.source}:{c.page}] ({c.section})\n{c.content}" for c in chunks
    ]
    evidence_block = "\n\n".join(evidence_lines) if evidence_lines else "None"

    tools_block = _format_tool_calls_summary(tool_calls, verifications)

    example_tag = chunks[0].citation_tag if chunks else "[source:page]"
    system_prompt = (
        "You are an Enterprise Knowledge & Ops Copilot.\n"
        "STRICT GROUNDING RULES:\n"
        "1. Every factual claim derived from documentation MUST include an exact inline citation "
        f"in brackets like {example_tag} matching the evidence headers above. "
        "NEVER write the word 'source:' inside brackets (use [filename:page], NOT [source:filename:page]), "
        "and NEVER attach document citations to live SQL database balances or fields.\n"
        "2. Recognize minor user spelling typos (e.g. 'anual' for 'annual', 'leav' for 'leave', or misspelled employee names) when the retrieved evidence matches.\n"
        "3. Never invent citations, numbers, or database state.\n"
        "4. Only reply with the exact phrase "
        f"'{ABSTENTION_TEXT}' if none of the provided evidence or tool outputs relate to the question.\n"
        "5. When reporting operational database actions, summarize tool outputs and post-action "
        "SQL state-verification results accurately."
    )
    history_section = f"CONVERSATION HISTORY:\n{history_block}\n\n" if history_block else ""
    user_prompt = (
        f"{history_section}"
        f"EVIDENCE:\n{evidence_block}\n\n"
        f"TOOLS:\n{tools_block}\n\n"
        f"QUESTION:\n{query}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class AgentNodes:
    """Encapsulates dependencies and implements all LangGraph workflow node functions."""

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
        self.llm = llm
        self.retriever = retriever
        self.mcp_client = mcp_client
        self.ops_repo = ops_repo

    async def rewrite_query(self, state: AgentState) -> AgentState:
        """Rewrite context-dependent follow-up queries into standalone search queries."""
        raw_query = state["query"]
        history = state.get("chat_history") or []
        steps = list(state.get("steps", []))

        if not history:
            steps.append("rewrite_query -> standalone (no prior history)")
            return {"effective_query": raw_query, "steps": steps}

        rewritten = raw_query
        if self.settings.is_live_llm:
            history_text = "\n".join(
                f"{m.get('role', 'user')}: {str(m.get('content', ''))[:350]}"
                for m in history[-6:]
            )
            rewrite_prompt = (
                "Rewrite the user's latest message into a single clear, self-contained request using "
                "CONVERSATION HISTORY. Resolve both 3rd-person pronouns ('he', 'his', 'it', 'that') AND "
                "1st-person employee references ('I', 'my', 'me') or omitted leave type/reason if the "
                "history identifies the employee name or reason (e.g. 'not feeling well' -> sick leave). "
                "Keep any explicit IDs from the user message intact and NEVER invent employee IDs. "
                "If the latest message is already completely standalone, return it unchanged. "
                "Return ONLY the rewritten text.\n\n"
                f"History:\n{history_text}\n\nLatest message: {raw_query}"
            )
            try:
                resp = await self.llm.generate(
                    [
                        {"role": "system", "content": "You rewrite follow-up messages cleanly."},
                        {"role": "user", "content": rewrite_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=140,
                )
                candidate = resp.text.strip().strip('"').strip("'")
                if candidate and len(candidate) <= 500:
                    rewritten = candidate
            except Exception:
                rewritten = raw_query
        else:
            # Deterministic offline pronoun & 1st-person context resolver for mock CI/tests
            if re.search(
                r"\b(i|my|me|he|him|his|she|her|it|its|they|their|that|this|those|above|them|apply|submit)\b",
                raw_query,
                flags=re.IGNORECASE,
            ):
                prior_users = [m["content"] for m in history if m.get("role") == "user"]
                emp_name, _, leave_lt, _ = _infer_context_from_history(raw_query, history)
                context_bits = [b for b in [emp_name, f"{leave_lt} leave" if leave_lt else None, prior_users[-1] if prior_users else None] if b]
                if context_bits:
                    rewritten = f"{raw_query} (context: {', '.join(context_bits)})"

        steps.append(f"rewrite_query -> {rewritten!r}")
        return {"effective_query": rewritten, "steps": steps}

    async def route_query(self, state: AgentState) -> AgentState:
        """Dynamically classify query route (`rag`, `mcp_ops`, `hybrid`) and plan known upfront tools."""
        query = state.get("effective_query") or state["query"]
        history = state.get("chat_history") or []
        step_count = state.get("step_count", 0) + 1
        steps = list(state.get("steps", []))

        route, planned_tools = _heuristic_route_and_plan(query, chat_history=history)
        if not planned_tools and state["query"] != query:
            raw_route, raw_tools = _heuristic_route_and_plan(state["query"], chat_history=history)
            if raw_tools:
                route, planned_tools = raw_route, raw_tools
        needs_more_planning = False

        # In live LLM mode (OpenAI / NVIDIA NIM / Ollama), plan upfront tools via structured JSON
        if self.settings.is_live_llm:
            try:
                tool_defs = await self.mcp_client.list_tools()
                valid_names = {t.name for t in tool_defs}
                tool_desc = _format_tool_descriptions(tool_defs)
                history_text = "\n".join(
                    f"{m.get('role', 'user')}: {str(m.get('content', ''))[:250]}"
                    for m in history[-6:]
                )
                history_section = (
                    f"Recent conversation history:\n{history_text}\n\n" if history_text else ""
                )
                router_prompt = (
                    "Route the user request to one of: 'rag', 'mcp_ops', or 'hybrid'.\n"
                    "Return strict JSON: "
                    '{"route": "...", "tools": [{"name": "...", "arguments": {...}}], "has_more_steps": false}\n'
                    f"Today's date is {date.today().isoformat()}.\n"
                    "RULES:\n"
                    "- Use conversation history to resolve who the current employee is (e.g. Priya Sharma -> employee_id=1, Rahul Verma -> 2, Ananya Nair -> 3, Vikram Rao -> 4).\n"
                    "- ONLY plan tools whose required arguments are ALREADY known right now from the query, history, or defaults. NEVER guess missing IDs (like request_id or unknown employee_id).\n"
                    "- If additional dependent tools will still be needed AFTER these tools return their outputs, set 'has_more_steps': true (otherwise false).\n"
                    "- ONLY plan create_leave_request when the user explicitly commands creating/applying/submitting a request (e.g. 'apply leave', 'apply for leave', 'submit leave', 'create leave', 'apply leave by yourself'). When triggered, resolve employee_id from history (default 1 if Priya), leave_type ('sick' if unwell/ill, else 'annual'), days_requested (1 if omitted), start_date (Today's date if omitted), and short reason.\n"
                    "- When an employee only says they want to take leave or are not feeling well WITHOUT commanding you to submit/apply yet, DO NOT call create_leave_request — ONLY call get_employee with route='hybrid' so you check their live SQL balance alongside the leave policy and ask if they want you to submit it.\n"
                    "- Only use 'rag' with tools=[] and has_more_steps=false for pure general policy questions.\n\n"
                    f"{history_section}"
                    f"Available MCP tools:\n{tool_desc}\n\nQuery: {query}"
                )
                resp = await self.llm.generate(
                    [
                        {"role": "system", "content": "You are a strict JSON query router."},
                        {"role": "user", "content": router_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=450,
                )
                parsed = _parse_json_object(resp.text)
                candidate_route = parsed.get("route")
                raw_candidate_tools = parsed.get("tools")
                candidate_tools = _filter_valid_tools(raw_candidate_tools, valid_names)
                has_heuristic_write = any(
                    t["name"] in {"create_leave_request", "update_leave_status"}
                    for t in planned_tools
                )
                llm_has_write = any(
                    t["name"] in {"create_leave_request", "update_leave_status"}
                    for t in candidate_tools
                )
                if (
                    candidate_route in ("rag", "mcp_ops", "hybrid")
                    and not (has_heuristic_write and not llm_has_write)
                ):
                    route = candidate_route
                accept_candidate = isinstance(raw_candidate_tools, list) and (
                    (not has_heuristic_write and (bool(candidate_tools) or route == "rag"))
                    or (has_heuristic_write and llm_has_write)
                )
                if accept_candidate:
                    resolved_name, resolved_emp_id, _, _ = _infer_context_from_history(
                        state["query"], history
                    )
                    if resolved_emp_id is not None:
                        for t in candidate_tools:
                            if t["name"] == "create_leave_request" and not t["arguments"].get("employee_id"):
                                t["arguments"]["employee_id"] = resolved_emp_id
                            elif t["name"] == "get_employee" and resolved_name and not (
                                t["arguments"].get("employee_name") or t["arguments"].get("employee_id")
                            ):
                                t["arguments"] = {"employee_name": resolved_name}
                    planned_tools = candidate_tools
                    needs_more_planning = bool(parsed.get("has_more_steps", False)) and bool(
                        planned_tools
                    )
            except Exception:
                # Fall back gracefully to deterministic heuristic plan
                pass

        steps.append(
            f"route_query -> route={route}, planned_tools={[t['name'] for t in planned_tools]}"
        )
        return {
            "route": route,
            "planned_tools": planned_tools,
            "pending_tool_idx": 0,
            "step_count": step_count,
            "retry_count": state.get("retry_count", 0),
            "replan_round": 0,
            "needs_more_planning": needs_more_planning,
            "needs_tool_retry": False,
            "guardrail_halted": False,
            "steps": steps,
            "tool_calls": list(state.get("tool_calls", [])),
            "state_verifications": list(state.get("state_verifications", [])),
        }

    async def retrieve_rag(self, state: AgentState) -> AgentState:
        """Run Hybrid RAG (metadata pre-filter -> pgvector HNSW + BM25 -> RRF -> rerank)."""
        step_count = state.get("step_count", 0) + 1
        steps = list(state.get("steps", []))

        output = await self.retriever.retrieve(
            state.get("effective_query") or state["query"],
            metadata_filters=state.get("metadata_filters") or None,
            top_k=state.get("top_k") or self.settings.rerank_top_k,
        )
        steps.append(
            f"retrieve_rag -> vec={output.vector_count}, bm25={output.bm25_count}, "
            f"fused={output.fused_count}, kept={len(output.chunks)}, top_score={output.top_score}"
        )
        return {
            "step_count": step_count,
            "steps": steps,
            "retrieved_chunks": output.chunks,
            "retrieval_confident": output.confident,
            "top_rerank_score": output.top_score,
            "retrieval_ms": state.get("retrieval_ms", 0.0) + output.retrieval_ms,
            "rerank_ms": state.get("rerank_ms", 0.0) + output.rerank_ms,
            "embedding_tokens": state.get("embedding_tokens", 0) + output.embedding_tokens,
        }

    async def execute_mcp_tools(self, state: AgentState) -> AgentState:
        """Invoke the next planned SQL tool via Streamable HTTP MCP (POST /mcp) with guardrails."""
        step_count = state.get("step_count", 0) + 1
        max_steps = state.get("max_steps", self.settings.agent_max_steps)
        max_retries = state.get("max_retries", self.settings.agent_max_retries)
        retry_count = state.get("retry_count", 0)
        steps = list(state.get("steps", []))
        planned = state.get("planned_tools", [])
        idx = state.get("pending_tool_idx", 0)
        tool_calls = list(state.get("tool_calls", []))

        if step_count > max_steps or idx >= len(planned):
            steps.append(f"guardrail -> halted tool loop (step={step_count}, max_steps={max_steps})")
            return {
                "step_count": step_count,
                "guardrail_halted": step_count > max_steps,
                "needs_tool_retry": False,
                "last_tool_call": None,
                "steps": steps,
            }

        tool_spec = planned[idx]
        tool_name = str(tool_spec["name"])
        arguments = dict(tool_spec.get("arguments", {}))

        t0 = time.perf_counter()
        try:
            result = await self.mcp_client.call_tool(tool_name, arguments, stream=True)
        except Exception as exc:
            result = MCPToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                success=False,
                error=str(exc),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tool_calls.append(result)

        if not result.success:
            if retry_count < max_retries and step_count < max_steps:
                retry_count += 1
                steps.append(
                    f"execute_mcp_tools -> {tool_name} failed ({result.error}); "
                    f"bounded retry {retry_count}/{max_retries}"
                )
                return {
                    "step_count": step_count,
                    "retry_count": retry_count,
                    "pending_tool_idx": idx,
                    "needs_tool_retry": True,
                    "tool_calls": tool_calls,
                    "last_tool_call": result,
                    "mcp_ms": state.get("mcp_ms", 0.0) + elapsed_ms,
                    "steps": steps,
                }
            steps.append(
                f"execute_mcp_tools -> {tool_name} failed permanently after {retry_count} retries"
            )
            return {
                "step_count": step_count,
                "retry_count": retry_count,
                "pending_tool_idx": idx + 1,
                "needs_tool_retry": False,
                "needs_more_planning": True,
                "tool_calls": tool_calls,
                "last_tool_call": result,
                "mcp_ms": state.get("mcp_ms", 0.0) + elapsed_ms,
                "steps": steps,
            }

        steps.append(f"execute_mcp_tools -> {tool_name} succeeded ({elapsed_ms}ms)")
        return {
            "step_count": step_count,
            "pending_tool_idx": idx + 1,
            "needs_tool_retry": False,
            "tool_calls": tool_calls,
            "last_tool_call": result,
            "mcp_ms": state.get("mcp_ms", 0.0) + elapsed_ms,
            "steps": steps,
        }

    async def verify_sql_state(self, state: AgentState) -> AgentState:
        """Run post-action SQL read-back assertion confirming mutating MCP tool reached target state."""
        step_count = state.get("step_count", 0) + 1
        max_retries = state.get("max_retries", self.settings.agent_max_retries)
        max_steps = state.get("max_steps", self.settings.agent_max_steps)
        retry_count = state.get("retry_count", 0)
        steps = list(state.get("steps", []))
        verifications = list(state.get("state_verifications", []))
        last_call = state.get("last_tool_call")

        if not last_call or not last_call.mutating:
            return {"step_count": step_count, "needs_tool_retry": False, "steps": steps}

        t0 = time.perf_counter()
        ver = await verify_mutating_tool_state(self.ops_repo, last_call)
        ver_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        verifications.append(ver)

        needs_retry = False
        pending_idx = state.get("pending_tool_idx", 0)
        if not ver.passed and retry_count < max_retries and step_count < max_steps:
            retry_count += 1
            pending_idx = max(0, pending_idx - 1)
            needs_retry = True
            steps.append(
                f"verify_sql_state -> FAILED ({ver.assertion_message}); "
                f"retrying {retry_count}/{max_retries}"
            )
        else:
            steps.append(f"verify_sql_state -> passed={ver.passed} ({ver.assertion_message})")

        return {
            "step_count": step_count,
            "retry_count": retry_count,
            "pending_tool_idx": pending_idx,
            "needs_tool_retry": needs_retry,
            "state_verifications": verifications,
            "verification_ms": state.get("verification_ms", 0.0) + ver_ms,
            "steps": steps,
        }

    async def plan_next_tools(self, state: AgentState) -> AgentState:
        """Wave-Based ReAct: inspect executed tool outputs and plan remaining dependent tools."""
        step_count = state.get("step_count", 0) + 1
        replan_round = state.get("replan_round", 0) + 1
        max_replan = state.get("max_replan_rounds", self.settings.agent_max_replan_rounds)
        steps = list(state.get("steps", []))

        if not self.settings.is_live_llm or replan_round > max_replan:
            steps.append("plan_next_tools -> skipped (replan disabled or max rounds reached)")
            return {
                "step_count": step_count,
                "replan_round": replan_round,
                "planned_tools": [],
                "pending_tool_idx": 0,
                "needs_more_planning": False,
                "needs_tool_retry": False,
                "steps": steps,
            }

        query = state.get("effective_query") or state["query"]
        tool_calls = state.get("tool_calls", [])
        verifications = state.get("state_verifications", [])
        next_tools: list[dict[str, Any]] = []
        has_more_steps = False
        prompt_tokens = 0
        completion_tokens = 0
        llm_ms = 0.0

        try:
            tool_defs = await self.mcp_client.list_tools()
            valid_names = {t.name for t in tool_defs}
            tool_desc = _format_tool_descriptions(tool_defs)
            executed_summary = _format_tool_calls_summary(tool_calls, verifications)
            replan_prompt = (
                "You are planning the next wave of MCP tool calls based on tools ALREADY executed.\n"
                "Return strict JSON: "
                '{"tools": [{"name": "...", "arguments": {...}}], "has_more_steps": false}\n'
                f"Today's date is {date.today().isoformat()}.\n"
                "RULES:\n"
                "- Use real IDs/values from ALREADY EXECUTED TOOLS below to fill parameters for remaining dependent tools.\n"
                "- Do NOT repeat tools that already succeeded.\n"
                "- If all needed data is gathered (or an unrecoverable error occurred), return {\"tools\": [], \"has_more_steps\": false}.\n"
                "- Only set 'has_more_steps': true if another wave will still be needed AFTER these tools run.\n\n"
                f"User query: {query}\n\n"
                f"ALREADY EXECUTED TOOLS:\n{executed_summary}\n\n"
                f"Available MCP tools:\n{tool_desc}"
            )
            t0 = time.perf_counter()
            resp = await self.llm.generate(
                [
                    {"role": "system", "content": "You are a strict JSON ReAct next-step tool planner."},
                    {"role": "user", "content": replan_prompt},
                ],
                temperature=0.0,
                max_tokens=450,
            )
            llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            prompt_tokens = resp.prompt_tokens
            completion_tokens = resp.completion_tokens
            parsed = _parse_json_object(resp.text)
            next_tools = _filter_valid_tools(parsed.get("tools"), valid_names)
            has_more_steps = bool(parsed.get("has_more_steps", False)) and bool(next_tools)
        except Exception:
            next_tools = []
            has_more_steps = False

        steps.append(
            f"plan_next_tools -> round={replan_round}, next_tools={[t['name'] for t in next_tools]}"
        )
        return {
            "step_count": step_count,
            "replan_round": replan_round,
            "planned_tools": next_tools,
            "pending_tool_idx": 0,
            "retry_count": 0,
            "needs_tool_retry": False,
            "needs_more_planning": has_more_steps,
            "prompt_tokens": state.get("prompt_tokens", 0) + prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + completion_tokens,
            "llm_ms": state.get("llm_ms", 0.0) + llm_ms,
            "steps": steps,
        }

    async def synthesize_answer(self, state: AgentState) -> AgentState:
        """Build final grounded response (or prepare abstention when evidence is missing)."""
        step_count = state.get("step_count", 0) + 1
        steps = list(state.get("steps", []))
        route = state.get("route", "rag")
        chunks = state.get("retrieved_chunks", [])
        tool_calls = state.get("tool_calls", [])
        verifications = state.get("state_verifications", [])
        confident = state.get("retrieval_confident", False)

        # Strict low-confidence abstention for pure RAG queries
        if route == "rag" and (not confident or not chunks):
            steps.append(f"synthesize_answer -> low confidence ({state.get('top_rerank_score', 0.0)}), abstaining")
            return {
                "step_count": step_count,
                "steps": steps,
                "answer": ABSTENTION_TEXT,
                "abstained": True,
                "llm_messages": [],
            }

        messages = build_rag_synthesis_messages(
            query=state.get("effective_query") or state["query"],
            chunks=chunks,
            tool_calls=tool_calls,
            verifications=verifications,
            chat_history=state.get("chat_history") or [],
        )
        if state.get("defer_llm_generation", False):
            steps.append("synthesize_answer -> prepared messages for live token streaming")
            return {
                "step_count": step_count,
                "steps": steps,
                "answer": "",
                "abstained": False,
                "llm_messages": messages,
            }

        t0 = time.perf_counter()
        resp = await self.llm.generate(messages, temperature=0.0, max_tokens=700)
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        steps.append(f"synthesize_answer -> generated {resp.completion_tokens} tokens ({llm_ms}ms)")
        return {
            "step_count": step_count,
            "steps": steps,
            "answer": resp.text,
            "abstained": False,
            "llm_messages": messages,
            "prompt_tokens": state.get("prompt_tokens", 0) + resp.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + resp.completion_tokens,
            "llm_ms": state.get("llm_ms", 0.0) + llm_ms,
        }

    async def citation_guardrail(self, state: AgentState) -> AgentState:
        """Enforce [source:page] citation validity and abstention fallback."""
        step_count = state.get("step_count", 0) + 1
        steps = list(state.get("steps", []))

        if state.get("defer_llm_generation", False) and not state.get("abstained", False):
            steps.append("citation_guardrail -> deferred until SSE token stream completes")
            return {
                "step_count": step_count,
                "steps": steps,
                "citations": [],
                "abstained": False,
            }

        sanitized, citations, abstained = validate_and_extract_citations(
            answer=state.get("answer", ""),
            retrieved_chunks=state.get("retrieved_chunks", []),
            route=state.get("route", "rag"),
            retrieval_confident=state.get("retrieval_confident", False),
            has_tool_results=any(tc.success for tc in state.get("tool_calls", [])),
        )
        steps.append(
            f"citation_guardrail -> valid_citations={len(citations)}, abstained={abstained}"
        )
        return {
            "step_count": step_count,
            "steps": steps,
            "answer": sanitized,
            "citations": citations,
            "abstained": abstained,
        }
