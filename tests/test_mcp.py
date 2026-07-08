import sys
from pathlib import Path

from pi_python_lite.config import PiPythonLiteConfig
from pi_python_lite.mcp import (
    build_args_model,
    format_mcp_tool_result,
    load_mcp_tool_definitions,
    mcp_server_from_dict,
)


def _write_mock_mcp_server(path: Path) -> None:
    path.write_text(
        """
import json
import sys


def send(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\\n")
    sys.stdout.flush()


for line in sys.stdin:
    message = json.loads(line)
    method = message.get("method")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock", "version": "1.0"},
            },
        })
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        send({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {
                "tools": [
                    {
                        "name": "echo",
                        "description": "Echo one message.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "message": {"type": "string", "description": "Message to echo."}
                            },
                            "required": ["message"],
                        },
                    }
                ]
            },
        })
    elif method == "tools/call":
        arguments = message["params"].get("arguments") or {}
        send({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {
                "content": [{"type": "text", "text": "echo: " + arguments.get("message", "")}]
            },
        })
""".lstrip(),
        encoding="utf-8",
    )


def test_mcp_server_config_from_dict() -> None:
    server = mcp_server_from_dict(
        {
            "name": "demo",
            "command": "python",
            "args": ["server.py"],
            "tool_prefix": "demo_tools",
            "danger_level": "safe",
            "timeout": 3,
        }
    )

    assert server.name == "demo"
    assert server.args == ("server.py",)
    assert server.tool_prefix == "demo_tools"
    assert server.danger_level == "safe"
    assert server.timeout == 3.0


def test_build_args_model_from_json_schema() -> None:
    model = build_args_model(
        "EchoInput",
        {
            "type": "object",
            "properties": {
                "message": {"type": "string"},
                "count": {"type": "integer", "default": 1},
            },
            "required": ["message"],
        },
    )

    parsed = model(message="hi")
    assert parsed.message == "hi"
    assert parsed.count == 1


def test_format_mcp_tool_result_text_and_error() -> None:
    assert format_mcp_tool_result({"content": [{"type": "text", "text": "ok"}]}) == "ok"
    assert format_mcp_tool_result({"isError": True, "content": [{"type": "text", "text": "bad"}]}) == "[mcp tool error]\nbad"


def test_load_mcp_tool_definitions_discovers_and_invokes_stdio_tool(tmp_path: Path) -> None:
    server_script = tmp_path / "mock_mcp_server.py"
    _write_mock_mcp_server(server_script)
    config = PiPythonLiteConfig(
        mcp_enabled=True,
        mcp_servers=[
            {
                "name": "mock",
                "command": sys.executable,
                "args": [str(server_script)],
                "danger_level": "safe",
            }
        ],
    )

    definitions = load_mcp_tool_definitions(config=config)

    assert len(definitions) == 1
    assert definitions[0].name == "mcp_mock_echo"
    assert definitions[0].category == "mcp:mock"
    assert definitions[0].danger_level == "safe"
    assert definitions[0].to_langchain_tool().invoke({"message": "hello"}) == "echo: hello"
