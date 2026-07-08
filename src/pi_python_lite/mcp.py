"""Lightweight MCP stdio client and tool adapter.

This module implements the small subset of Model Context Protocol needed by
MemPilot: initialize a stdio server, list tools, and call a tool through
JSON-RPC. The discovered tools are converted into the project's ToolDefinition
format so existing LangGraph and permission-policy code can execute them.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from .config import PiPythonLiteConfig, load_config
from .tool_registry import DangerLevel, ToolDefinition

MCP_PROTOCOL_VERSION = "2025-06-18"
MCP_TRANSPORTS = {"stdio"}
DEFAULT_MCP_TIMEOUT = 30.0
DEFAULT_MCP_DANGER_LEVEL: DangerLevel = "command"


class MCPError(RuntimeError):
    """Raised when an MCP server cannot be contacted or returns an error."""


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    command: str
    args: tuple[str, ...] = ()
    cwd: str | None = None
    env: dict[str, str] | None = None
    transport: Literal["stdio"] = "stdio"
    enabled: bool = True
    tool_prefix: str | None = None
    danger_level: DangerLevel = DEFAULT_MCP_DANGER_LEVEL
    timeout: float = DEFAULT_MCP_TIMEOUT


@dataclass(frozen=True)
class MCPToolInfo:
    server: MCPServerConfig
    name: str
    description: str
    input_schema: dict[str, Any]
    agent_name: str


def _sanitize_tool_name(value: str) -> str:
    selected = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip())
    selected = selected.strip("_-")
    return selected or "tool"


def _validate_danger_level(value: Any) -> DangerLevel:
    selected = value or DEFAULT_MCP_DANGER_LEVEL
    if selected not in {"safe", "network", "write", "command", "destructive"}:
        raise ValueError("mcp server danger_level must be one of: safe, network, write, command, destructive")
    return selected


def _as_str_list(name: str, value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"mcp server {name} must be a list of strings")
    return tuple(value)


def _as_str_dict(name: str, value: Any) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or any(not isinstance(key, str) or not isinstance(item, str) for key, item in value.items()):
        raise ValueError(f"mcp server {name} must be an object with string values")
    return dict(value)


def mcp_server_from_dict(raw: dict[str, Any]) -> MCPServerConfig:
    name = raw.get("name")
    command = raw.get("command")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("mcp server name must be a non-empty string")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("mcp server command must be a non-empty string")

    transport = raw.get("transport", "stdio")
    if transport not in MCP_TRANSPORTS:
        raise ValueError("mcp server transport must be stdio")

    cwd = raw.get("cwd")
    if cwd is not None and not isinstance(cwd, str):
        raise ValueError("mcp server cwd must be a string")

    tool_prefix = raw.get("tool_prefix")
    if tool_prefix is not None and not isinstance(tool_prefix, str):
        raise ValueError("mcp server tool_prefix must be a string")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("mcp server enabled must be a boolean")

    timeout = raw.get("timeout", DEFAULT_MCP_TIMEOUT)
    if not isinstance(timeout, int | float) or timeout <= 0:
        raise ValueError("mcp server timeout must be a positive number")

    return MCPServerConfig(
        name=name.strip(),
        command=command.strip(),
        args=_as_str_list("args", raw.get("args")),
        cwd=cwd,
        env=_as_str_dict("env", raw.get("env")),
        transport="stdio",
        enabled=enabled,
        tool_prefix=tool_prefix.strip() if tool_prefix and tool_prefix.strip() else None,
        danger_level=_validate_danger_level(raw.get("danger_level")),
        timeout=float(timeout),
    )


def mcp_servers_from_config(config: PiPythonLiteConfig | None = None) -> list[MCPServerConfig]:
    loaded = config or load_config()
    return [mcp_server_from_dict(raw) for raw in loaded.mcp_servers or []]


class MCPStdioClient:
    def __init__(self, server: MCPServerConfig):
        self.server = server
        self._process: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._responses: queue.Queue[dict[str, Any]] = queue.Queue()
        self._request_id = 0

    def __enter__(self) -> "MCPStdioClient":
        env = os.environ.copy()
        if self.server.env:
            env.update(self.server.env)
        cwd = Path(self.server.cwd).resolve() if self.server.cwd else None
        self._process = subprocess.Popen(
            [self.server.command, *self.server.args],
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
        self._process = None

    def _read_stdout(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict):
                self._responses.put(message)

    def _send(self, payload: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise MCPError(f"MCP server {self.server.name} is not running")
        process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        process.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._request_id += 1
        request_id = self._request_id
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        self._send(payload)

        while True:
            try:
                response = self._responses.get(timeout=self.server.timeout)
            except queue.Empty as exc:
                raise MCPError(f"MCP server {self.server.name} timed out during {method}") from exc
            if response.get("id") != request_id:
                continue
            if response.get("error"):
                raise MCPError(f"MCP server {self.server.name} {method} error: {response['error']}")
            return response.get("result")

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        self._send(payload)

    def initialize(self) -> Any:
        result = self.request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "MemPilot", "version": "0.1.0"},
            },
        )
        self.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        result = self.request("tools/list")
        tools = result.get("tools") if isinstance(result, dict) else None
        if not isinstance(tools, list):
            raise MCPError(f"MCP server {self.server.name} returned invalid tools/list result")
        return [tool for tool in tools if isinstance(tool, dict)]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        return format_mcp_tool_result(result)


def format_mcp_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)

    content = result.get("content")
    is_error = bool(result.get("isError"))
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
    elif content is not None:
        parts.append(str(content))
    else:
        parts.append(json.dumps(result, ensure_ascii=False))

    text = "\n".join(part for part in parts if part)
    return f"[mcp tool error]\n{text}" if is_error else text


def _json_schema_type_to_python(schema: dict[str, Any]) -> Any:
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        schema_type = next((item for item in schema_type if item != "null"), None)
    if schema_type == "string":
        return str
    if schema_type == "integer":
        return int
    if schema_type == "number":
        return float
    if schema_type == "boolean":
        return bool
    if schema_type == "array":
        return list[Any]
    if schema_type == "object":
        return dict[str, Any]
    return Any


def build_args_model(model_name: str, input_schema: dict[str, Any]) -> type[BaseModel]:
    properties = input_schema.get("properties") if isinstance(input_schema, dict) else None
    required = set(input_schema.get("required") or []) if isinstance(input_schema, dict) else set()
    if not isinstance(properties, dict):
        properties = {}

    fields: dict[str, tuple[Any, Any]] = {}
    for field_name, field_schema in properties.items():
        if not isinstance(field_name, str) or not isinstance(field_schema, dict):
            continue
        annotation = _json_schema_type_to_python(field_schema)
        description = field_schema.get("description") if isinstance(field_schema.get("description"), str) else None
        default = ... if field_name in required else field_schema.get("default", None)
        fields[field_name] = (annotation, Field(default, description=description))

    if not fields:
        return create_model(model_name)
    return create_model(model_name, **fields)


def discover_mcp_tools(server: MCPServerConfig) -> list[MCPToolInfo]:
    prefix = _sanitize_tool_name(server.tool_prefix or server.name)
    with MCPStdioClient(server) as client:
        tools = client.list_tools()

    discovered: list[MCPToolInfo] = []
    for raw_tool in tools:
        name = raw_tool.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        description = raw_tool.get("description")
        input_schema = raw_tool.get("inputSchema") or raw_tool.get("input_schema") or {"type": "object", "properties": {}}
        if not isinstance(input_schema, dict):
            input_schema = {"type": "object", "properties": {}}
        discovered.append(
            MCPToolInfo(
                server=server,
                name=name,
                description=description if isinstance(description, str) and description.strip() else f"MCP tool {name} from {server.name}.",
                input_schema=input_schema,
                agent_name=f"mcp_{prefix}_{_sanitize_tool_name(name)}",
            )
        )
    return discovered


def _make_mcp_execute(server: MCPServerConfig, tool_name: str):
    def execute(**kwargs) -> str:
        with MCPStdioClient(server) as client:
            return client.call_tool(tool_name, dict(kwargs))

    return execute


def build_mcp_tool_definition(info: MCPToolInfo) -> ToolDefinition:
    model_name = "".join(part.capitalize() for part in info.agent_name.split("_")) + "Input"
    return ToolDefinition(
        name=info.agent_name,
        description=f"[MCP:{info.server.name}] {info.description}",
        args_schema=build_args_model(model_name, info.input_schema),
        execute=_make_mcp_execute(info.server, info.name),
        category=f"mcp:{info.server.name}",
        danger_level=info.server.danger_level,
        requires_network=info.server.danger_level == "network",
    )


def load_mcp_tool_definitions(
    *,
    config: PiPythonLiteConfig | None = None,
    enabled: bool | None = None,
) -> list[ToolDefinition]:
    loaded = config or load_config()
    if enabled is None:
        enabled = bool(loaded.mcp_enabled)
    if not enabled:
        return []

    definitions: list[ToolDefinition] = []
    for server in mcp_servers_from_config(loaded):
        if not server.enabled:
            continue
        for info in discover_mcp_tools(server):
            definitions.append(build_mcp_tool_definition(info))
    return definitions
