"""Parameterized read/write SQL tools exposed by the custom MCP server."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from copilot.db.repositories import OpsRepository
from copilot.schemas.mcp import MCPToolCallResult, MCPToolDefinition


# -----------------------------------------------------------------------------
# Strict Pydantic Argument Schemas (input validation before parameterized SQL)
# -----------------------------------------------------------------------------
class ListIncidentsArgs(BaseModel):
    status: Literal["open", "acknowledged", "mitigating", "resolved"] | None = None
    severity: Literal["P0", "P1", "P2", "P3"] | None = None
    service_name: str | None = Field(default=None, max_length=64, pattern=r"^[a-z0-9\-]+$")
    limit: int = Field(default=10, ge=1, le=50)


class GetServiceHealthArgs(BaseModel):
    service_name: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-z0-9\-]+$")


class GetDeploymentHistoryArgs(BaseModel):
    service_name: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-z0-9\-]+$")
    limit: int = Field(default=5, ge=1, le=20)


class CreateIncidentArgs(BaseModel):
    title: str = Field(..., min_length=5, max_length=200)
    service_name: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-z0-9\-]+$")
    severity: Literal["P0", "P1", "P2", "P3"]
    description: str = Field(..., min_length=5, max_length=1000)
    owner: str = Field(default="copilot-agent", min_length=2, max_length=64)


class UpdateIncidentStatusArgs(BaseModel):
    incident_id: int = Field(..., ge=1)
    new_status: Literal["open", "acknowledged", "mitigating", "resolved"]
    resolution_note: str = Field(default="", max_length=1000)


class AcknowledgeAlertArgs(BaseModel):
    incident_id: int = Field(..., ge=1)
    owner: str = Field(..., min_length=2, max_length=64)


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
            name="list_incidents",
            description="List operational incidents filtered by status, severity, or service_name.",
            args_model=ListIncidentsArgs,
            mutating=False,
            handler=self._handle_list_incidents,
        )
        self._register(
            name="get_service_health",
            description="Fetch current service tier, health status, active version, and error budget.",
            args_model=GetServiceHealthArgs,
            mutating=False,
            handler=self._handle_get_service_health,
        )
        self._register(
            name="get_deployment_history",
            description="Fetch recent production/canary deployments for a given service.",
            args_model=GetDeploymentHistoryArgs,
            mutating=False,
            handler=self._handle_get_deployment_history,
        )
        self._register(
            name="create_incident",
            description="Create a new operational incident in PostgreSQL (mutating write tool).",
            args_model=CreateIncidentArgs,
            mutating=True,
            handler=self._handle_create_incident,
        )
        self._register(
            name="update_incident_status",
            description="Transition an existing incident status (e.g. open -> mitigating -> resolved).",
            args_model=UpdateIncidentStatusArgs,
            mutating=True,
            handler=self._handle_update_incident_status,
        )
        self._register(
            name="acknowledge_alert",
            description="Acknowledge an incident and assign an on-call owner.",
            args_model=AcknowledgeAlertArgs,
            mutating=True,
            handler=self._handle_acknowledge_alert,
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
    async def _handle_list_incidents(self, args: ListIncidentsArgs) -> dict[str, Any]:
        rows = await self.ops_repo.list_incidents(
            status=args.status,
            severity=args.severity,
            service_name=args.service_name,
            limit=args.limit,
        )
        return {"data": {"incidents": rows, "count": len(rows)}}

    async def _handle_get_service_health(self, args: GetServiceHealthArgs) -> dict[str, Any]:
        svc = await self.ops_repo.get_service_health(args.service_name)
        if not svc:
            raise ValueError(f"Service '{args.service_name}' not found")
        return {"data": svc}

    async def _handle_get_deployment_history(
        self, args: GetDeploymentHistoryArgs
    ) -> dict[str, Any]:
        rows = await self.ops_repo.get_deployment_history(args.service_name, limit=args.limit)
        return {"data": {"service_name": args.service_name, "deployments": rows, "count": len(rows)}}

    async def _handle_create_incident(self, args: CreateIncidentArgs) -> dict[str, Any]:
        created = await self.ops_repo.create_incident(
            title=args.title,
            service_name=args.service_name,
            severity=args.severity,
            description=args.description,
            owner=args.owner,
        )
        return {
            "data": created,
            "expected_post_state": {
                "entity_type": "incident",
                "entity_id": created["incident_id"],
                "expected": {
                    "service_name": args.service_name,
                    "severity": args.severity,
                    "status": "open",
                },
            },
        }

    async def _handle_update_incident_status(
        self, args: UpdateIncidentStatusArgs
    ) -> dict[str, Any]:
        updated = await self.ops_repo.update_incident_status(
            incident_id=args.incident_id,
            new_status=args.new_status,
            resolution_note=args.resolution_note,
        )
        expected: dict[str, Any] = {"status": args.new_status}
        if args.resolution_note:
            expected["resolution_note"] = args.resolution_note
        return {
            "data": updated,
            "expected_post_state": {
                "entity_type": "incident",
                "entity_id": args.incident_id,
                "expected": expected,
            },
        }

    async def _handle_acknowledge_alert(self, args: AcknowledgeAlertArgs) -> dict[str, Any]:
        updated = await self.ops_repo.acknowledge_alert(
            incident_id=args.incident_id,
            owner=args.owner,
        )
        return {
            "data": updated,
            "expected_post_state": {
                "entity_type": "incident",
                "entity_id": args.incident_id,
                "expected": {"status": "acknowledged", "owner": args.owner},
            },
        }

