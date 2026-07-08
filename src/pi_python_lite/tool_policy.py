"""Configurable permission policy for tool execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .config import PiPythonLiteConfig
from .tool_registry import ToolDefinition


ToolPolicyAction = Literal["ask", "auto", "deny"]


@dataclass(frozen=True)
class ToolPermissionPolicy:
    default: ToolPolicyAction = "ask"
    write: ToolPolicyAction | None = None
    command: ToolPolicyAction | None = None
    destructive: ToolPolicyAction | None = None
    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()


def policy_from_config(config: PiPythonLiteConfig) -> ToolPermissionPolicy:
    return ToolPermissionPolicy(
        default=(config.tool_policy or "ask"),  # type: ignore[arg-type]
        write=config.tool_write_policy,  # type: ignore[arg-type]
        command=config.tool_command_policy,  # type: ignore[arg-type]
        destructive=config.tool_destructive_policy,  # type: ignore[arg-type]
        allow=frozenset(config.tool_allow or []),
        deny=frozenset(config.tool_deny or []),
    )


def resolve_tool_policy(definition: ToolDefinition, policy: ToolPermissionPolicy) -> ToolPolicyAction:
    """Resolve one tool's permission action.

    Precedence:
    1. Explicit tool deny list.
    2. Explicit tool allow list.
    3. Danger-level policy.
    4. Global default policy.
    """
    if definition.name in policy.deny:
        return "deny"
    if definition.name in policy.allow:
        return "auto"
    if definition.danger_level == "write" and policy.write:
        return policy.write
    if definition.danger_level == "command" and policy.command:
        return policy.command
    if definition.danger_level == "destructive" and policy.destructive:
        return policy.destructive
    return policy.default


def format_tool_policy(policy: ToolPermissionPolicy) -> str:
    return "\n".join(
        [
            f"tool_policy={policy.default}",
            f"tool_write_policy={policy.write or '-'}",
            f"tool_command_policy={policy.command or '-'}",
            f"tool_destructive_policy={policy.destructive or '-'}",
            f"tool_allow={','.join(sorted(policy.allow)) or '-'}",
            f"tool_deny={','.join(sorted(policy.deny)) or '-'}",
        ]
    )
