"""工具注册层测试。"""

from pydantic import BaseModel

from pi_python_lite.tool_registry import ToolDefinition, filter_tool_definitions
from pi_python_lite.tools import ALL_TOOLS, DEFAULT_TOOLS, TOOL_DEFINITIONS, get_langchain_tools, get_tool_definitions


class EmptyInput(BaseModel):
    pass


def noop_tool() -> str:
    return "ok"


def test_all_tool_definitions_build_langchain_tools() -> None:
    definition_names = [definition.name for definition in TOOL_DEFINITIONS]
    langchain_tool_names = [agent_tool.name for agent_tool in ALL_TOOLS]

    assert langchain_tool_names == definition_names


def test_default_tools_exclude_write_and_bash() -> None:
    langchain_tool_names = {agent_tool.name for agent_tool in DEFAULT_TOOLS}

    assert "read_file_tool" in langchain_tool_names
    assert "list_files_tool" in langchain_tool_names
    assert "get_weather_tool" in langchain_tool_names
    assert "write_file_tool" not in langchain_tool_names
    assert "edit_file_tool" not in langchain_tool_names
    assert "run_bash_tool" not in langchain_tool_names


def test_tool_definition_permission_filters() -> None:
    safe_names = {definition.name for definition in get_tool_definitions()}
    no_network_names = {definition.name for definition in get_tool_definitions(allow_network=False)}
    write_names = {definition.name for definition in get_tool_definitions(allow_write=True)}
    bash_names = {definition.name for definition in get_tool_definitions(allow_bash=True)}

    assert "get_weather_tool" in safe_names
    assert "get_weather_tool" not in no_network_names
    assert "write_file_tool" in write_names
    assert "edit_file_tool" in write_names
    assert "run_bash_tool" in bash_names


def test_tool_definition_filter_supports_destructive_tools() -> None:
    definition = ToolDefinition(
        name="delete_file_tool",
        description="Delete a file.",
        args_schema=EmptyInput,
        execute=noop_tool,
        danger_level="destructive",
    )

    assert filter_tool_definitions([definition]) == []
    assert filter_tool_definitions([definition], allow_destructive=True) == [definition]


def test_tool_definitions_keep_metadata() -> None:
    definitions = {definition.name: definition for definition in TOOL_DEFINITIONS}

    assert definitions["read_file_tool"].danger_level == "safe"
    assert definitions["write_file_tool"].danger_level == "write"
    assert definitions["edit_file_tool"].danger_level == "write"
    assert definitions["run_bash_tool"].danger_level == "command"
    assert definitions["get_weather_tool"].requires_network is True


def test_langchain_tool_invokes_original_function(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hello.txt").write_text("hello", encoding="utf-8")
    tools = {agent_tool.name: agent_tool for agent_tool in get_langchain_tools()}

    assert tools["read_file_tool"].invoke({"path": "hello.txt"}) == "hello"
