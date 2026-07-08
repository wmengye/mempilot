"""LangGraph agent 层。

这个模块是 pi 自定义 agent loop 的 Python/LangGraph 替代实现。
当前图里有两个节点：

- agent：调用聊天模型
- tools：执行模型请求调用的工具

整体流程是：

START -> agent -> maybe tools -> agent -> END
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .config import load_config
from .prompts import (
    AGENT_SYSTEM_PROMPT,
    RAG_MEMORY_SYSTEM_PROMPT,
    SHORT_TERM_MEMORY_SYSTEM_PROMPT,
    SUMMARY_MEMORY_SYSTEM_PROMPT,
)
from .tool_registry import ToolDefinition
from .tools import TOOL_DEFINITIONS, get_langchain_tools


PermissionDecision = Literal["allow", "deny", "deny_by_policy", "allow_always"]
PermissionCallback = Callable[[ToolDefinition, dict[str, Any]], PermissionDecision]
DANGEROUS_LEVELS = {"write", "command", "destructive"}


@dataclass
class ToolTrace:
    """一次工具调用的调试记录。"""

    name: str
    args: dict[str, Any]
    result: str
    permission: str | None = None


@dataclass
class AgentTrace:
    """一次 agent 运行的调试结果。"""

    answer: str
    tool_calls: list[ToolTrace]


AgentStreamEventType = Literal["token", "tool_call", "tool_result", "final"]


@dataclass
class AgentStreamEvent:
    """One streamed agent event.

    `token` carries model text, `tool_call` announces a requested tool,
    `tool_result` carries the executed/denied tool result, and `final` carries
    the complete trace.
    """

    type: AgentStreamEventType
    text: str = ""
    tool_call: ToolTrace | None = None
    trace: AgentTrace | None = None


def create_default_model(model_name: str | None = None) -> BaseChatModel:
    """根据 .env 或传入参数创建默认的 OpenAI 兼容聊天模型。"""
    load_dotenv()
    config = load_config()
    selected_model = model_name or config.model or os.getenv("OPENAI_MODEL") or os.getenv("DEEPSEEK_MODEL") or "gpt-4o-mini"
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    base_url = config.base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL")

    kwargs: dict[str, str] = {"model": selected_model}
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)


def create_agent_graph(model: BaseChatModel | None = None, tools: list[BaseTool] | None = None):
    """构建一个支持工具调用的最小 LangGraph agent。"""
    chat_model = model or create_default_model()
    agent_tools = tools if tools is not None else get_langchain_tools()
    model_with_tools = chat_model.bind_tools(agent_tools)

    def call_model(state: MessagesState) -> dict[str, list[BaseMessage]]:
        response = model_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(agent_tools))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    return builder.compile()


def _message_content_to_text(content: Any) -> str:
    """把 LangChain message content 转成方便打印的文本。"""
    if isinstance(content, str):
        return content
    return str(content)


def _stream_chunk_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                value = item.get("text") or item.get("content")
                if isinstance(value, str):
                    parts.append(value)
        return "".join(parts)
    return ""


def _tool_definitions_by_name(definitions: list[ToolDefinition] | None = None) -> dict[str, ToolDefinition]:
    """按工具名索引工具定义，执行权限判断时使用。"""
    return {definition.name: definition for definition in (definitions or TOOL_DEFINITIONS)}


def _needs_permission(definition: ToolDefinition | None) -> bool:
    """判断工具是否需要用户确认后才能执行。"""
    if definition is None:
        return False
    return definition.danger_level in DANGEROUS_LEVELS


def _always_requires_permission(definition: ToolDefinition | None) -> bool:
    """destructive 工具即使用户选了 allow_always，也必须每次确认。"""
    if definition is None:
        return False
    return definition.danger_level == "destructive"


def _build_initial_messages(
    prompt: str,
    history_messages: list[BaseMessage] | None = None,
    skills_context: str | None = None,
    summary_memory: str | None = None,
    rag_memory: str | None = None,
) -> list[BaseMessage]:
    """组装发给模型的初始消息，包含三层记忆和当前输入。"""
    messages: list[BaseMessage] = [SystemMessage(content=AGENT_SYSTEM_PROMPT)]
    if skills_context:
        messages.append(SystemMessage(content=skills_context))
    if summary_memory:
        messages.append(SystemMessage(content=f"{SUMMARY_MEMORY_SYSTEM_PROMPT}\n\n{summary_memory}"))
    if rag_memory:
        messages.append(SystemMessage(content=f"{RAG_MEMORY_SYSTEM_PROMPT}\n\n{rag_memory}"))
    if history_messages:
        messages.append(SystemMessage(content=SHORT_TERM_MEMORY_SYSTEM_PROMPT))
        messages.extend(history_messages)
    messages.append(HumanMessage(content=prompt))
    return messages


def _execute_tool_call(
    tool_call: dict[str, Any],
    *,
    tools_by_name: dict[str, BaseTool],
    definitions_by_name: dict[str, ToolDefinition],
    always_allowed_tools: set[str],
    permission_callback: PermissionCallback | None,
) -> ToolTrace:
    name = tool_call["name"]
    args = tool_call.get("args") or {}
    agent_tool = tools_by_name.get(name)
    definition = definitions_by_name.get(name)
    permission: str | None = None

    if agent_tool is None:
        result = f"[tool error] unknown tool: {name}"
    else:
        permission_required = _needs_permission(definition) and (
            name not in always_allowed_tools or _always_requires_permission(definition)
        )
        if permission_required:
            decision = permission_callback(definition, args) if permission_callback else "deny"
            permission = decision
            if decision == "deny":
                result = f"[tool denied] user denied permission for {name}"
            elif decision == "deny_by_policy":
                result = f"[tool denied by policy] policy denied permission for {name}"
            else:
                if decision == "allow_always" and not _always_requires_permission(definition):
                    always_allowed_tools.add(name)
                try:
                    result = str(agent_tool.invoke(args))
                except Exception as exc:
                    result = f"[tool error] {type(exc).__name__}: {exc}"
        else:
            try:
                result = str(agent_tool.invoke(args))
            except Exception as exc:
                result = f"[tool error] {type(exc).__name__}: {exc}"

    return ToolTrace(name=name, args=args, result=result, permission=permission)


def run_agent_with_trace(
    prompt: str,
    model: BaseChatModel | None = None,
    tools: list[BaseTool] | None = None,
    tool_definitions: list[ToolDefinition] | None = None,
    history_messages: list[BaseMessage] | None = None,
    skills_context: str | None = None,
    summary_memory: str | None = None,
    rag_memory: str | None = None,
    permission_callback: PermissionCallback | None = None,
    max_steps: int = 5,
) -> AgentTrace:
    """运行一次 agent，并显式记录 tool call 过程。

    这个函数是教学/调试用的透明版本。普通运行仍然用 LangGraph 图；
    debug 运行则手动展开模型请求工具、执行工具、回传工具结果的过程。
    """
    chat_model = model or create_default_model()
    agent_tools = tools if tools is not None else get_langchain_tools()
    model_with_tools = chat_model.bind_tools(agent_tools)
    tools_by_name = {agent_tool.name: agent_tool for agent_tool in agent_tools}
    definitions_by_name = _tool_definitions_by_name(tool_definitions)
    always_allowed_tools: set[str] = set()
    messages = _build_initial_messages(prompt, history_messages, skills_context, summary_memory, rag_memory)
    traces: list[ToolTrace] = []

    for _ in range(max_steps):
        assistant_message = model_with_tools.invoke(messages)
        messages.append(assistant_message)

        tool_calls = getattr(assistant_message, "tool_calls", None) or []
        if not tool_calls:
            return AgentTrace(answer=_message_content_to_text(assistant_message.content), tool_calls=traces)

        for tool_call in tool_calls:
            tool_call_id = tool_call.get("id")
            trace = _execute_tool_call(
                tool_call,
                tools_by_name=tools_by_name,
                definitions_by_name=definitions_by_name,
                always_allowed_tools=always_allowed_tools,
                permission_callback=permission_callback,
            )
            traces.append(trace)
            messages.append(ToolMessage(content=trace.result, tool_call_id=tool_call_id or trace.name))

    return AgentTrace(answer=f"[agent stopped] reached max_steps={max_steps}", tool_calls=traces)


def run_agent_stream(
    prompt: str,
    model: BaseChatModel | None = None,
    tools: list[BaseTool] | None = None,
    tool_definitions: list[ToolDefinition] | None = None,
    history_messages: list[BaseMessage] | None = None,
    skills_context: str | None = None,
    summary_memory: str | None = None,
    rag_memory: str | None = None,
    permission_callback: PermissionCallback | None = None,
    max_steps: int = 5,
):
    """Run one agent turn and yield local stream events."""
    chat_model = model or create_default_model()
    agent_tools = tools if tools is not None else get_langchain_tools()
    model_with_tools = chat_model.bind_tools(agent_tools)
    tools_by_name = {agent_tool.name: agent_tool for agent_tool in agent_tools}
    definitions_by_name = _tool_definitions_by_name(tool_definitions)
    always_allowed_tools: set[str] = set()
    messages = _build_initial_messages(prompt, history_messages, skills_context, summary_memory, rag_memory)
    traces: list[ToolTrace] = []

    for _ in range(max_steps):
        chunks = []
        token_parts: list[str] = []
        for chunk in model_with_tools.stream(messages):
            chunks.append(chunk)
            token = _stream_chunk_text(getattr(chunk, "content", ""))
            if token:
                token_parts.append(token)
                yield AgentStreamEvent(type="token", text=token)

        if not chunks:
            assistant_message = model_with_tools.invoke(messages)
            token = _message_content_to_text(assistant_message.content)
            if token:
                token_parts.append(token)
                yield AgentStreamEvent(type="token", text=token)
        else:
            assistant_message = chunks[0]
            for chunk in chunks[1:]:
                assistant_message += chunk

        messages.append(assistant_message)
        tool_calls = getattr(assistant_message, "tool_calls", None) or []
        if not tool_calls:
            answer = "".join(token_parts) or _message_content_to_text(assistant_message.content)
            yield AgentStreamEvent(type="final", trace=AgentTrace(answer=answer, tool_calls=traces))
            return

        for tool_call in tool_calls:
            preview = ToolTrace(
                name=tool_call["name"],
                args=tool_call.get("args") or {},
                result="",
                permission=None,
            )
            yield AgentStreamEvent(type="tool_call", tool_call=preview)
            trace = _execute_tool_call(
                tool_call,
                tools_by_name=tools_by_name,
                definitions_by_name=definitions_by_name,
                always_allowed_tools=always_allowed_tools,
                permission_callback=permission_callback,
            )
            traces.append(trace)
            yield AgentStreamEvent(type="tool_result", tool_call=trace, text=trace.result)
            messages.append(ToolMessage(content=trace.result, tool_call_id=tool_call.get("id") or trace.name))

    trace = AgentTrace(answer=f"[agent stopped] reached max_steps={max_steps}", tool_calls=traces)
    yield AgentStreamEvent(type="final", trace=trace, text=trace.answer)


def run_agent(
    prompt: str,
    model: BaseChatModel | None = None,
    tools: list[BaseTool] | None = None,
    history_messages: list[BaseMessage] | None = None,
    skills_context: str | None = None,
    summary_memory: str | None = None,
    rag_memory: str | None = None,
) -> str:
    """运行一次用户输入，并返回最终 assistant 文本。"""
    graph = create_agent_graph(model=model, tools=tools)
    messages = _build_initial_messages(prompt, history_messages, skills_context, summary_memory, rag_memory)
    result: dict[str, Any] = graph.invoke({"messages": messages})
    messages = result["messages"]
    final = messages[-1]
    content = final.content
    if isinstance(content, str):
        return content
    return str(content)
