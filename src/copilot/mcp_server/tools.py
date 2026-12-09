"""Parameterized read/write SQL tools exposed by the custom MCP server."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from copilot.db.repositories import OpsRepository
from copilot.schemas.mcp import MCPToolCallResult, MCPToolDefinition


# -----------------------------------------------------------------------------
# Strict Pydantic Argument Schemas (input validation before parameterized SQL)
# -----------------------------------------------------------------------------
class ListEmployeesArgs(BaseModel):
    department: str | None = Field(default=None, pattern=r"^[a-z0-9\-_]+$")
    employment_type: Literal["full_time", "intern", "contractor"] | None = None
    limit: int = Field(default=20, ge=1, le=50)


class GetEmployeeArgs(BaseModel):
    employee_id: int | None = Field(default=None, ge=1)
    employee_name: str | None = Field(
        default=None,
        min_length=2,
        max_length=80,
        pattern=r"^[A-Za-z0-9\-_. ]+$",
    )

    @model_validator(mode="after")
    def _require_identifier(self) -> GetEmployeeArgs:
        if self.employee_id is None and not self.employee_name:
            raise ValueError("Provide either employee_id or employee_name")
        return self


class ListLeaveRequestsArgs(BaseModel):
    status: Literal["pending", "approved", "rejected", "cancelled"] | None = None
    department: str | None = Field(default=None, pattern=r"^[a-z0-9\-_]+$")
    leave_type: Literal["annual", "sick", "wfh", "parental"] | None = None
    limit: int = Field(default=20, ge=1, le=50)


class GetLeaveRequestArgs(BaseModel):
    request_id: int = Field(..., ge=1)


class CreateLeaveRequestArgs(BaseModel):
    employee_id: int = Field(..., ge=1)
    leave_type: Literal["annual", "sick", "wfh", "parental"]
    days_requested: int = Field(..., ge=1, le=90)
    start_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    reason: str = Field(..., min_length=3, max_length=500)


class UpdateLeaveStatusArgs(BaseModel):
    request_id: int = Field(..., ge=1)
    new_status: Literal["pending", "approved", "rejected", "cancelled"]
    reviewed_by: str = Field(default="", max_length=64, pattern=r"^[a-z0-9\-_]*$")
    reviewer_note: str = Field(default="", max_length=500)


@dataclass(slots=True)
class RegisteredTool:
    definition: MCPToolDefinition
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], Awaitable[dict[str, Any]]]


class MCPToolRegistry:
    """Registry binding Pydantic-validated MCP tools to parameterized OpsRepository queries."""

    def __init__(self, ops_repo: OpsRepository) -> None:
        self.ops_repo = ops_repo
        self._tools: dict[str, RegisteredTool] = {}
        self._register_builtin_tools()

    def _register(
        self,
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        mutating: bool,
        handler: Callable[[Any], Awaitable[dict[str, Any]]],
    ) -> None:
        definition = MCPToolDefinition(
            name=name,
            description=description,
            inputSchema=args_model.model_json_schema(),
            mutating=mutating,
        )
        self._tools[name] = RegisteredTool(
            definition=definition,
            args_model=args_model,
            handler=handler,
        )

    def _register_builtin_tools(self) -> None:
        self._register(
            name="list_employees",
            description="List company employees filtered by department or employment_type.",
            args_model=ListEmployeesArgs,
            mutating=False,
            handler=self._handle_list_employees,
        )
        self._register(
            name="get_employee",
            description="Look up an employee's role, manager, and leave balances by employee_id or employee_name.",
            args_model=GetEmployeeArgs,
            mutating=False,
            handler=self._handle_get_employee,
        )
        self._register(
            name="list_leave_requests",
            description="List employee leave requests filtered by status, department, or leave_type.",
            args_model=ListLeaveRequestsArgs,
            mutating=False,
            handler=self._handle_list_leave_requests,
        )
        self._register(
            name="get_leave_request",
            description="Fetch full details for a single leave request by request_id.",
            args_model=GetLeaveRequestArgs,
            mutating=False,
            handler=self._handle_get_leave_request,
        )
        self._register(
            name="create_leave_request",
            description="Create a new employee leave request in PostgreSQL (mutating write tool).",
            args_model=CreateLeaveRequestArgs,
            mutating=True,
            handler=self._handle_create_leave_request,
        )
        self._register(
            name="update_leave_status",
            description=(
                "Approve, reject, or cancel a leave request in PostgreSQL and deduct "
                "annual/sick leave balance upon approval (mutating write tool)."
            ),
            args_model=UpdateLeaveStatusArgs,
            mutating=True,
            handler=self._handle_update_leave_status,
        )

    def list_definitions(self) -> list[MCPToolDefinition]:
        return [entry.definition for entry in self._tools.values()]

    def is_mutating(self, tool_name: str) -> bool:
        entry = self._tools.get(tool_name)
        return entry.definition.mutating if entry else False

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> MCPToolCallResult:
        t0 = time.perf_counter()
        entry = self._tools.get(tool_name)
        if not entry:
            return MCPToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                success=False,
                error=f"Unknown MCP tool '{tool_name}'",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            validated = entry.args_model.model_validate(arguments)
        except ValidationError as exc:
            return MCPToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                success=False,
                mutating=entry.definition.mutating,
                error=f"Invalid tool arguments: {exc.errors()}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            payload = await entry.handler(validated)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return MCPToolCallResult(
                tool_name=tool_name,
                arguments=validated.model_dump(),
                success=True,
                mutating=entry.definition.mutating,
                data=payload.get("data"),
                expected_post_state=payload.get("expected_post_state"),
                latency_ms=latency_ms,
            )
        except Exception as exc:
            return MCPToolCallResult(
                tool_name=tool_name,
                arguments=validated.model_dump(),
                success=False,
                mutating=entry.definition.mutating,
                error=str(exc),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    # --- Handlers ---
    async def _handle_list_employees(self, args: ListEmployeesArgs) -> dict[str, Any]:
        rows = await self.ops_repo.list_employees(
            department=args.department,
            employment_type=args.employment_type,
            limit=args.limit,
        )
        return {"data": {"employees": rows, "count": len(rows)}}

    async def _handle_get_employee(self, args: GetEmployeeArgs) -> dict[str, Any]:
        emp = await self.ops_repo.get_employee(
            employee_id=args.employee_id,
            employee_name=args.employee_name,
        )
        if not emp:
            ident = args.employee_id or args.employee_name
            raise ValueError(f"Employee '{ident}' not found")
        return {"data": emp}

    async def _handle_list_leave_requests(self, args: ListLeaveRequestsArgs) -> dict[str, Any]:
        rows = await self.ops_repo.list_leave_requests(
            status=args.status,
            department=args.department,
            leave_type=args.leave_type,
            limit=args.limit,
        )
        return {"data": {"leave_requests": rows, "count": len(rows)}}

    async def _handle_get_leave_request(self, args: GetLeaveRequestArgs) -> dict[str, Any]:
        req = await self.ops_repo.get_leave_request(args.request_id)
        if not req:
            raise ValueError(f"Leave request #{args.request_id} not found")
        return {"data": req}

    async def _handle_create_leave_request(self, args: CreateLeaveRequestArgs) -> dict[str, Any]:
        created = await self.ops_repo.create_leave_request(
            employee_id=args.employee_id,
            leave_type=args.leave_type,
            days_requested=args.days_requested,
            start_date=args.start_date,
            reason=args.reason,
        )
        return {
            "data": created,
            "expected_post_state": {
                "entity_type": "leave_request",
                "entity_id": created["request_id"],
                "expected": {
                    "employee_id": args.employee_id,
                    "leave_type": args.leave_type,
                    "status": "pending",
                },
            },
        }

    async def _handle_update_leave_status(self, args: UpdateLeaveStatusArgs) -> dict[str, Any]:
        updated = await self.ops_repo.update_leave_status(
            request_id=args.request_id,
            new_status=args.new_status,
            reviewed_by=args.reviewed_by,
            reviewer_note=args.reviewer_note,
        )
        expected: dict[str, Any] = {"status": args.new_status}
        if args.reviewed_by:
            expected["reviewed_by"] = args.reviewed_by
        if args.reviewer_note:
            expected["reviewer_note"] = args.reviewer_note
        return {
            "data": updated,
            "expected_post_state": {
                "entity_type": "leave_request",
                "entity_id": args.request_id,
                "expected": expected,
            },
        }
