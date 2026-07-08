from pydantic import BaseModel

from pi_python_lite.config import PiPythonLiteConfig
from pi_python_lite.tool_policy import ToolPermissionPolicy, format_tool_policy, policy_from_config, resolve_tool_policy
from pi_python_lite.tool_registry import ToolDefinition


class EmptyInput(BaseModel):
    pass


def fake_execute() -> str:
    return "ok"


def _definition(name: str, danger_level: str) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=name,
        args_schema=EmptyInput,
        execute=fake_execute,
        danger_level=danger_level,  # type: ignore[arg-type]
    )


def test_policy_from_config_defaults_to_ask() -> None:
    policy = policy_from_config(PiPythonLiteConfig())

    assert policy == ToolPermissionPolicy(default="ask")


def test_resolve_tool_policy_uses_precedence() -> None:
    write_tool = _definition("write_file_tool", "write")
    bash_tool = _definition("run_bash_tool", "command")
    edit_tool = _definition("edit_file_tool", "write")

    policy = ToolPermissionPolicy(
        default="ask",
        write="deny",
        command="auto",
        allow=frozenset({"edit_file_tool"}),
        deny=frozenset({"run_bash_tool"}),
    )

    assert resolve_tool_policy(write_tool, policy) == "deny"
    assert resolve_tool_policy(bash_tool, policy) == "deny"
    assert resolve_tool_policy(edit_tool, policy) == "auto"


def test_format_tool_policy_is_readable() -> None:
    policy = ToolPermissionPolicy(default="deny", allow=frozenset({"edit_file_tool"}))

    formatted = format_tool_policy(policy)

    assert "tool_policy=deny" in formatted
    assert "tool_allow=edit_file_tool" in formatted
