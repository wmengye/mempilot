"""摘要记忆自动压缩。

第二层记忆由 session 旁边的 ``.summary.md`` 保存。
本模块负责把短期窗口之外的旧对话增量压缩进摘要文件。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from .graph import create_default_model
from .prompts import SUMMARY_COMPRESSION_SYSTEM_PROMPT
from .session import JsonlSessionStore, SessionEntry


DEFAULT_SUMMARY_THRESHOLD = 40
DEFAULT_SUMMARY_KEEP_RECENT = 20
SUMMARY_MAX_HISTORY_CHARS = 24_000

SummaryFunction = Callable[[str, str], str]


@dataclass(frozen=True)
class SummaryCompressionState:
    """记录摘要已经处理到哪条 session entry。"""

    last_summarized_entry_id: str | None = None


@dataclass(frozen=True)
class SummaryCompressionResult:
    """一次摘要压缩结果。"""

    status: str
    previous_summary: str
    new_summary: str
    summarized_count: int
    kept_recent_count: int
    last_summarized_entry_id: str | None = None
    reason: str | None = None


def summary_state_path(store: JsonlSessionStore) -> Path:
    """返回当前 session 对应的摘要状态文件路径。"""
    return store.path.with_suffix(".summary.state.json")


def read_summary_state(store: JsonlSessionStore) -> SummaryCompressionState:
    """读取摘要压缩状态。"""
    path = summary_state_path(store)
    if not path.exists():
        return SummaryCompressionState()
    raw = json.loads(path.read_text(encoding="utf-8"))
    value = raw.get("last_summarized_entry_id")
    return SummaryCompressionState(last_summarized_entry_id=value if isinstance(value, str) else None)


def write_summary_state(store: JsonlSessionStore, state: SummaryCompressionState) -> None:
    """写入摘要压缩状态。"""
    path = summary_state_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"last_summarized_entry_id": state.last_summarized_entry_id},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def format_entries_for_summary(entries: list[SessionEntry], max_chars: int = SUMMARY_MAX_HISTORY_CHARS) -> str:
    """把 session entries 格式化为摘要模型输入。"""
    lines = []
    for entry in entries:
        content = entry.content.strip()
        if not content:
            continue
        lines.append(f"[{entry.role}] {content}")

    text = "\n\n".join(lines)
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def select_entries_for_summary(
    entries: list[SessionEntry],
    *,
    threshold: int = DEFAULT_SUMMARY_THRESHOLD,
    keep_recent: int = DEFAULT_SUMMARY_KEEP_RECENT,
    state: SummaryCompressionState | None = None,
    force: bool = False,
) -> list[SessionEntry]:
    """选择需要增量摘要的历史消息。

    只处理 system/user/assistant，跳过 tool 日志。
    保留最近 keep_recent 条作为第一层短期记忆。
    """
    if threshold < 1:
        raise ValueError("threshold must be positive")
    if keep_recent < 0:
        raise ValueError("keep_recent must not be negative")

    eligible = [entry for entry in entries if entry.role in {"system", "user", "assistant"}]
    if not force and len(eligible) <= threshold:
        return []

    recent_ids = {entry.id for entry in eligible[-keep_recent:]} if keep_recent > 0 else set()
    last_summarized_id = state.last_summarized_entry_id if state else None
    last_index = -1
    if last_summarized_id:
        for index, entry in enumerate(eligible):
            if entry.id == last_summarized_id:
                last_index = index

    return [
        entry
        for index, entry in enumerate(eligible)
        if index > last_index and entry.id not in recent_ids
    ]


def summarize_with_model(
    previous_summary: str,
    history_text: str,
    model: BaseChatModel | None = None,
) -> str:
    """调用模型生成新的摘要记忆。"""
    chat_model = model or create_default_model()
    response = chat_model.invoke(
        [
            SystemMessage(content=SUMMARY_COMPRESSION_SYSTEM_PROMPT),
            HumanMessage(
                content="\n\n".join(
                    [
                        "已有摘要：",
                        previous_summary or "(empty)",
                        "需要合并进摘要的新历史：",
                        history_text,
                    ]
                )
            ),
        ]
    )
    content = response.content
    return content if isinstance(content, str) else str(content)


def compress_summary_if_needed(
    store: JsonlSessionStore,
    *,
    threshold: int = DEFAULT_SUMMARY_THRESHOLD,
    keep_recent: int = DEFAULT_SUMMARY_KEEP_RECENT,
    force: bool = False,
    model: BaseChatModel | None = None,
    summarize_fn: SummaryFunction | None = None,
) -> SummaryCompressionResult:
    """按阈值把旧对话增量压缩进摘要文件。"""
    entries = store.read_entries()
    previous_summary = store.read_summary()
    state = read_summary_state(store)
    candidates = select_entries_for_summary(
        entries,
        threshold=threshold,
        keep_recent=keep_recent,
        state=state,
        force=force,
    )

    kept_recent_count = min(
        keep_recent,
        len([entry for entry in entries if entry.role in {"system", "user", "assistant"}]),
    )
    if not candidates:
        return SummaryCompressionResult(
            status="skipped",
            previous_summary=previous_summary,
            new_summary=previous_summary,
            summarized_count=0,
            kept_recent_count=kept_recent_count,
            last_summarized_entry_id=state.last_summarized_entry_id,
            reason="no eligible history outside the short-term window",
        )

    history_text = format_entries_for_summary(candidates)
    new_summary = (
        summarize_fn(previous_summary, history_text)
        if summarize_fn
        else summarize_with_model(previous_summary, history_text, model=model)
    ).strip()
    if not new_summary:
        raise ValueError("summary model returned empty content")

    last_id = candidates[-1].id
    store.write_summary(new_summary)
    write_summary_state(store, SummaryCompressionState(last_summarized_entry_id=last_id))

    return SummaryCompressionResult(
        status="compressed",
        previous_summary=previous_summary,
        new_summary=new_summary,
        summarized_count=len(candidates),
        kept_recent_count=kept_recent_count,
        last_summarized_entry_id=last_id,
    )
