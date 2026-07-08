"""Agent 图层测试。"""

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from pi_python_lite.config import PiPythonLiteConfig, write_config
from pi_python_lite.graph import create_default_model, run_agent_stream, run_agent_with_trace
from pi_python_lite.tools import ALL_TOOLS
from pi_python_lite.tool_registry import ToolDefinition


class ToolCapableFakeModel(FakeMessagesListChatModel):
    """让 fake model 支持 bind_tools，方便测试 tool calling trace。"""

    def bind_tools(self, tools, **kwargs):
        return self


class CapturingToolCapableFakeModel(ToolCapableFakeModel):
    """记录模型实际收到的 messages，方便测试短期记忆是否进入上下文。"""

    def invoke(self, input, config=None, **kwargs):
        captured_inputs = getattr(self, "captured_inputs", [])
        captured_inputs.append(list(input))
        object.__setattr__(self, "captured_inputs", captured_inputs)
        return super().invoke(input, config=config, **kwargs)


def test_create_default_model_reads_model_and_base_url_from_config(tmp_path, monkeypatch) -> None:
    captured_kwargs = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("pi_python_lite.graph.ChatOpenAI", FakeChatOpenAI)
    write_config(PiPythonLiteConfig(model="configured-model", base_url="https://example.test/v1"))

    create_default_model()

    assert captured_kwargs["model"] == "configured-model"
    assert captured_kwargs["base_url"] == "https://example.test/v1"


def test_run_agent_with_trace_records_tool_call() -> None:
    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file_tool",
                        "args": {"path": "README.md", "limit": 1},
                        "id": "call-readme",
                    }
                ],
            ),
            AIMessage(content="README 已读取。"),
        ]
    )

    trace = run_agent_with_trace("读取 README", model=model)

    assert trace.answer == "README 已读取。"
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0].name == "read_file_tool"
    assert trace.tool_calls[0].args == {"path": "README.md", "limit": 1}
    assert "MemPilot" in trace.tool_calls[0].result


def test_run_agent_stream_yields_tokens_and_final_trace() -> None:
    model = ToolCapableFakeModel(responses=[AIMessage(content="hello stream")])

    events = list(run_agent_stream("say hello", model=model, tools=[]))

    assert "".join(event.text for event in events if event.type == "token") == "hello stream"
    assert events[-1].type == "final"
    assert events[-1].trace.answer == "hello stream"
    assert events[-1].trace.tool_calls == []


def test_run_agent_stream_yields_tool_events() -> None:
    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file_tool",
                        "args": {"path": "README.md", "limit": 1},
                        "id": "call-readme",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )

    events = list(run_agent_stream("read README", model=model, tools=ALL_TOOLS))

    assert [event.type for event in events if event.type.startswith("tool")] == ["tool_call", "tool_result"]
    tool_result = next(event for event in events if event.type == "tool_result")
    assert tool_result.tool_call.name == "read_file_tool"
    assert "MemPilot" in tool_result.tool_call.result
    assert events[-1].type == "final"
    assert events[-1].trace.answer == "done"
    assert len(events[-1].trace.tool_calls) == 1


def test_run_agent_with_trace_sends_history_before_current_prompt() -> None:
    model = CapturingToolCapableFakeModel(responses=[AIMessage(content="我记得上下文。")])
    history_messages = [
        HumanMessage(content="我常用 Python。"),
        AIMessage(content="好的，我记住了。"),
    ]

    trace = run_agent_with_trace("我常用什么语言？", model=model, history_messages=history_messages)

    captured_messages = model.captured_inputs[0]
    assert trace.answer == "我记得上下文。"
    assert isinstance(captured_messages[0], SystemMessage)
    assert "优先调用" in captured_messages[0].content
    assert isinstance(captured_messages[1], SystemMessage)
    assert "短期记忆" in captured_messages[1].content
    assert [message.content for message in captured_messages] == [
        captured_messages[0].content,
        captured_messages[1].content,
        "我常用 Python。",
        "好的，我记住了。",
        "我常用什么语言？",
    ]


def test_run_agent_with_trace_sends_summary_before_short_term_memory() -> None:
    model = CapturingToolCapableFakeModel(responses=[AIMessage(content="我记得摘要。")])
    history_messages = [HumanMessage(content="最近问题")]

    trace = run_agent_with_trace(
        "项目目标是什么？",
        model=model,
        history_messages=history_messages,
        summary_memory="用户目标是理解 piagent 并做 Python 衍生项目。",
    )

    captured_messages = model.captured_inputs[0]
    assert trace.answer == "我记得摘要。"
    assert "工具型 agent" in captured_messages[0].content
    assert "摘要记忆" in captured_messages[1].content
    assert "Python 衍生项目" in captured_messages[1].content
    assert "短期记忆" in captured_messages[2].content
    assert captured_messages[3].content == "最近问题"
    assert captured_messages[4].content == "项目目标是什么？"


def test_run_agent_with_trace_sends_rag_memory_between_summary_and_short_term_memory() -> None:
    model = CapturingToolCapableFakeModel(responses=[AIMessage(content="我会结合长期记忆。")])
    history_messages = [HumanMessage(content="最近问题")]

    trace = run_agent_with_trace(
        "我长期偏好什么技术？",
        model=model,
        history_messages=history_messages,
        summary_memory="用户正在学习 piagent。",
        rag_memory="[记忆 1] 用户长期偏好 Python 和 LangGraph。",
    )

    captured_messages = model.captured_inputs[0]
    assert trace.answer == "我会结合长期记忆。"
    assert "摘要记忆" in captured_messages[1].content
    assert "向量记忆" in captured_messages[2].content
    assert "Python 和 LangGraph" in captured_messages[2].content
    assert "短期记忆" in captured_messages[3].content
    assert captured_messages[4].content == "最近问题"
    assert captured_messages[5].content == "我长期偏好什么技术？"


def test_run_agent_with_trace_sends_skills_before_memory() -> None:
    model = CapturingToolCapableFakeModel(responses=[AIMessage(content="skill used")])

    trace = run_agent_with_trace(
        "write python",
        model=model,
        history_messages=[HumanMessage(content="previous")],
        skills_context="## Skill: python-coding\nWrite clear Python.",
        summary_memory="summary memory",
        rag_memory="rag memory",
    )

    captured_messages = model.captured_inputs[0]
    assert trace.answer == "skill used"
    assert "Skill: python-coding" in captured_messages[1].content
    assert "summary memory" in captured_messages[2].content
    assert "rag memory" in captured_messages[3].content
    assert captured_messages[5].content == "previous"


def test_run_agent_with_trace_sends_tool_use_instruction_without_history() -> None:
    model = CapturingToolCapableFakeModel(responses=[AIMessage(content="好的。")])

    trace = run_agent_with_trace("日本东京的天气是什么情况？", model=model)

    captured_messages = model.captured_inputs[0]
    assert trace.answer == "好的。"
    assert isinstance(captured_messages[0], SystemMessage)
    assert "查询实时天气" in captured_messages[0].content
    assert captured_messages[-1].content == "日本东京的天气是什么情况？"


def test_dangerous_tool_is_denied_without_permission_callback(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file_tool",
                        "args": {"path": "created.txt", "content": "hello"},
                        "id": "call-write",
                    }
                ],
            ),
            AIMessage(content="写入被拒绝。"),
        ]
    )

    trace = run_agent_with_trace("写一个文件", model=model, tools=ALL_TOOLS)

    assert trace.tool_calls[0].permission == "deny"
    assert "[tool denied]" in trace.tool_calls[0].result
    assert not (tmp_path / "created.txt").exists()


def test_dangerous_tool_can_be_denied_by_policy(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file_tool",
                        "args": {"path": "created.txt", "content": "hello"},
                        "id": "call-write",
                    }
                ],
            ),
            AIMessage(content="策略拒绝写入。"),
        ]
    )

    trace = run_agent_with_trace(
        "写一个文件",
        model=model,
        tools=ALL_TOOLS,
        permission_callback=lambda _definition, _args: "deny_by_policy",
    )

    assert trace.tool_calls[0].permission == "deny_by_policy"
    assert "[tool denied by policy]" in trace.tool_calls[0].result
    assert not (tmp_path / "created.txt").exists()


def test_dangerous_tool_can_be_allowed_once(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file_tool",
                        "args": {"path": "created.txt", "content": "hello"},
                        "id": "call-write",
                    }
                ],
            ),
            AIMessage(content="写入完成。"),
        ]
    )

    trace = run_agent_with_trace(
        "写一个文件",
        model=model,
        tools=ALL_TOOLS,
        permission_callback=lambda _definition, _args: "allow",
    )

    assert trace.tool_calls[0].permission == "allow"
    assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "hello"


def test_allow_always_skips_next_same_tool_prompt(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    callback_count = 0

    def allow_always(_definition, _args):
        nonlocal callback_count
        callback_count += 1
        return "allow_always"

    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file_tool",
                        "args": {"path": "one.txt", "content": "one"},
                        "id": "call-write-one",
                    },
                    {
                        "name": "write_file_tool",
                        "args": {"path": "two.txt", "content": "two"},
                        "id": "call-write-two",
                    },
                ],
            ),
            AIMessage(content="两个文件都写好了。"),
        ]
    )

    trace = run_agent_with_trace(
        "写两个文件",
        model=model,
        tools=ALL_TOOLS,
        permission_callback=allow_always,
    )

    assert callback_count == 1
    assert trace.tool_calls[0].permission == "allow_always"
    assert trace.tool_calls[1].permission is None
    assert (tmp_path / "one.txt").read_text(encoding="utf-8") == "one"
    assert (tmp_path / "two.txt").read_text(encoding="utf-8") == "two"


def test_allow_always_does_not_allow_other_dangerous_tools(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    decisions = ["allow_always", "deny"]

    def decide(_definition, _args):
        return decisions.pop(0)

    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file_tool",
                        "args": {"path": "one.txt", "content": "one"},
                        "id": "call-write",
                    },
                    {
                        "name": "run_bash_tool",
                        "args": {"command": "echo should-not-run"},
                        "id": "call-bash",
                    },
                ],
            ),
            AIMessage(content="处理完成。"),
        ]
    )

    trace = run_agent_with_trace(
        "写文件后运行命令",
        model=model,
        tools=ALL_TOOLS,
        permission_callback=decide,
    )

    assert decisions == []
    assert trace.tool_calls[0].permission == "allow_always"
    assert trace.tool_calls[1].permission == "deny"
    assert "[tool denied]" in trace.tool_calls[1].result
    assert (tmp_path / "one.txt").read_text(encoding="utf-8") == "one"


class DeleteFileInput(BaseModel):
    path: str = Field(description="File to delete.")


def fake_delete_file(path: str) -> str:
    return f"deleted {path}"


def test_destructive_tool_requires_permission_every_time(monkeypatch) -> None:
    decisions = ["allow_always", "deny"]

    def decide(_definition, _args):
        return decisions.pop(0)

    definition = ToolDefinition(
        name="delete_file_tool",
        description="Delete a file.",
        args_schema=DeleteFileInput,
        execute=fake_delete_file,
        danger_level="destructive",
    )
    destructive_tool = definition.to_langchain_tool()
    monkeypatch.setattr("pi_python_lite.graph.TOOL_DEFINITIONS", [definition])
    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "delete_file_tool",
                        "args": {"path": "one.txt"},
                        "id": "call-delete-one",
                    },
                    {
                        "name": "delete_file_tool",
                        "args": {"path": "two.txt"},
                        "id": "call-delete-two",
                    },
                ],
            ),
            AIMessage(content="处理完成。"),
        ]
    )

    trace = run_agent_with_trace(
        "删除两个文件",
        model=model,
        tools=[destructive_tool],
        permission_callback=decide,
    )

    assert decisions == []
    assert trace.tool_calls[0].permission == "allow_always"
    assert trace.tool_calls[0].result == "deleted one.txt"
    assert trace.tool_calls[1].permission == "deny"
    assert "[tool denied]" in trace.tool_calls[1].result


class RemoteEchoInput(BaseModel):
    message: str = Field(description="Message.")


def remote_echo(message: str) -> str:
    return f"remote: {message}"


def test_dynamic_tool_definition_metadata_controls_permission() -> None:
    definition = ToolDefinition(
        name="mcp_demo_echo",
        description="Remote echo.",
        args_schema=RemoteEchoInput,
        execute=remote_echo,
        category="mcp:demo",
        danger_level="command",
    )
    model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "mcp_demo_echo",
                        "args": {"message": "hello"},
                        "id": "call-mcp",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )

    trace = run_agent_with_trace(
        "call remote tool",
        model=model,
        tools=[definition.to_langchain_tool()],
        tool_definitions=[definition],
        permission_callback=lambda _definition, _args: "deny_by_policy",
    )

    assert trace.tool_calls[0].permission == "deny_by_policy"
    assert "[tool denied by policy]" in trace.tool_calls[0].result
