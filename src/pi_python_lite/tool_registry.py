"""工具注册层。

这个模块模仿 piagent 的 ToolDefinition 思路：

先用统一结构描述一个工具，再把它转换成 LangChain/LangGraph 可调用的 tool。
这样工具不只是一个函数，还携带名称、描述、参数 schema、分类和风险等级。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel

DangerLevel = Literal["safe", "network", "write", "command", "destructive"]


@dataclass(frozen=True)
class ToolDefinition:
    """项目自己的工具定义格式，类似 piagent 的 ToolDefinition 简化版。"""

    name: str
    description: str
    args_schema: type[BaseModel]
    execute: Callable[..., str]
    category: str = "general"
    danger_level: DangerLevel = "safe"
    requires_network: bool = False

    def to_langchain_tool(self) -> BaseTool:
        """转换成 LangChain tool，供 bind_tools 和 ToolNode 使用。"""
        return StructuredTool.from_function(
            func=self.execute,
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
        )


def build_langchain_tools(definitions: Sequence[ToolDefinition]) -> list[BaseTool]:
    """把一组 ToolDefinition 统一转换成 LangChain tools。"""
    return [definition.to_langchain_tool() for definition in definitions]


def filter_tool_definitions(
    definitions: Sequence[ToolDefinition],
    *,
    allow_write: bool = False,
    allow_command: bool = False,
    allow_destructive: bool = False,
    allow_network: bool = True,
) -> list[ToolDefinition]:
    """按权限开关筛选本轮允许暴露给 agent 的工具。

    默认策略是：
    - safe：允许，因为只读或低风险。
    - network：允许，因为它不会修改本地文件，但可用 --no-network 关闭。
    - write：默认禁止，需要显式允许。
    - command：默认禁止，需要显式允许。
    - destructive：默认禁止，需要显式允许，并且运行时仍应每次确认。
    """
    allowed: list[ToolDefinition] = []
    for definition in definitions:
        if definition.danger_level == "safe":
            allowed.append(definition)
        elif definition.danger_level == "network" and allow_network:
            allowed.append(definition)
        elif definition.danger_level == "write" and allow_write:
            allowed.append(definition)
        elif definition.danger_level == "command" and allow_command:
            allowed.append(definition)
        elif definition.danger_level == "destructive" and allow_destructive:
            allowed.append(definition)

    return allowed
