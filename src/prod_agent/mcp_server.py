"""MCP server: the tool registry, exposed over the Model Context Protocol.

MCP is how tools stop being private to one harness: any MCP client
(Claude Code, an IDE, another agent) can list and call these tools over
stdio JSON-RPC. The important design point is that exposure does not
change policy — calls go through the same ``tools.execute_tool`` path as
the agent loop, so deny rules, workspace confinement, injection scan,
and output caps all still apply.

Approval semantics differ by necessity: there is no human attached to
this process to prompt. So write tools are **denied by default** in MCP
mode; set ``PROD_AGENT_MCP_APPROVE_WRITES=1`` to allow them (only when
the MCP client provides its own approval UI and you trust it). The
``read_only`` classification is published as MCP ``readOnlyHint``
annotations so clients can do their own risk-tiering.

Uses the official ``mcp`` Python SDK (low-level Server API, so the tool
list is built from the registry at runtime, not decorators). Optional
dependency: ``pip install "prod-agent[infra]"``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .guardrails import DenyRules
from .tools import ToolRegistry, builtin_tools, execute_tool


def _registry(workspace: str | Path, with_memory: bool) -> ToolRegistry:
    tools = builtin_tools(workspace)
    if with_memory:
        from .memory import memory_from_env, memory_tools

        memory = memory_from_env(Path(workspace) / ".prod-agent" / "memory.jsonl")
        tools = tools + memory_tools(memory, session_id="mcp")
    return ToolRegistry(tools)


def build_server(
    workspace: str | Path = ".",
    *,
    approve_writes: bool = False,
    with_memory: bool = True,
) -> Any:
    """Construct the MCP Server (not yet serving)."""
    try:
        import mcp.types as types
        from mcp.server import Server
    except ImportError as exc:
        raise RuntimeError(
            "mcp SDK is not installed; pip install \"prod-agent[infra]\""
        ) from exc

    registry = _registry(workspace, with_memory)
    deny_rules = DenyRules()

    def approve(name: str, args: dict[str, Any]) -> tuple[bool, str]:
        if approve_writes:
            return True, ""
        return False, (
            "write tools are denied in MCP mode (no human attached to "
            "approve); set PROD_AGENT_MCP_APPROVE_WRITES=1 to allow"
        )

    async def list_tools(ctx: Any, params: Any) -> Any:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=spec.name,
                    description=spec.description,
                    input_schema=spec.parameters,
                    annotations=types.ToolAnnotations(
                        read_only_hint=spec.read_only,
                        destructive_hint=not spec.read_only,
                    ),
                )
                for spec in (registry.get(n) for n in registry.names())
                if spec is not None
            ]
        )

    async def call_tool(ctx: Any, params: Any) -> Any:
        status, content, _malformed = execute_tool(
            registry,
            params.name,
            dict(params.arguments or {}),
            deny_rules=deny_rules,
            approve=approve,
            mode="confirm",
        )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=content)],
            is_error=status != "ok",
        )

    server = Server(
        "production-agent",
        version="0.2.0",
        instructions=(
            "Workspace file/shell tools with read/write classification. "
            "Write tools are denied unless the operator enabled them."
        ),
    )
    server.add_request_handler("tools/list", types.PaginatedRequestParams, list_tools)
    server.add_request_handler("tools/call", types.CallToolRequestParams, call_tool)
    return server


def serve_stdio(workspace: str | Path = ".") -> int:
    """Serve MCP over stdio until the client disconnects."""
    import asyncio

    from mcp.server.stdio import stdio_server

    approve_writes = os.environ.get("PROD_AGENT_MCP_APPROVE_WRITES") == "1"
    server = build_server(workspace, approve_writes=approve_writes)

    async def _run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )

    asyncio.run(_run())
    return 0
