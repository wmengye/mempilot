"""JSONL 会话存储测试。"""

import os
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from pi_python_lite.session import (
    JsonlSessionStore,
    copy_session,
    export_session_to_markdown,
    filter_session_entries,
    format_session_markdown,
    fork_session,
    format_session_entry,
    get_active_session_path,
    inspect_session_file,
    list_session_files,
    set_active_session_path,
)


def test_jsonl_session_store_appends_and_reads_entries(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")

    store.append("user", "hello")
    store.append("assistant", "hi")

    entries = store.read_entries()
    assert [entry.role for entry in entries] == ["user", "assistant"]
    assert [entry.content for entry in entries] == ["hello", "hi"]


def test_jsonl_session_store_converts_to_messages(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("user", "hello")

    assert store.to_messages() == [{"role": "user", "content": "hello"}]


def test_jsonl_session_store_converts_recent_entries_to_langchain_messages(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("system", "system prompt")
    store.append("user", "first question")
    store.append("assistant", "first answer")
    store.append("tool", "tool output")
    store.append("user", "second question")

    messages = store.to_langchain_messages(limit=3)

    assert [type(message) for message in messages] == [HumanMessage, AIMessage, HumanMessage]
    assert [message.content for message in messages] == ["first question", "first answer", "second question"]


def test_jsonl_session_store_can_disable_short_term_memory(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("system", "system prompt")

    assert store.to_langchain_messages(limit=0) == []


def test_jsonl_session_store_keeps_tool_metadata(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append(
        "tool",
        "tool result",
        tool_name="read_file_tool",
        args={"path": "README.md"},
        permission=None,
        sequence=1,
    )

    entry = store.read_entries()[0]
    assert entry.role == "tool"
    assert entry.content == "tool result"
    assert entry.metadata == {
        "tool_name": "read_file_tool",
        "args": {"path": "README.md"},
        "permission": None,
        "sequence": 1,
    }


def test_jsonl_session_store_reads_and_writes_summary_memory(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")

    assert store.summary_path == tmp_path / "session.summary.md"
    assert store.read_summary() == ""

    store.write_summary("用户正在学习 pi-python-lite。")

    assert store.read_summary() == "用户正在学习 pi-python-lite。"


def test_list_session_files_returns_jsonl_files_newest_first(tmp_path: Path) -> None:
    old_store = JsonlSessionStore(tmp_path / "old.jsonl")
    new_store = JsonlSessionStore(tmp_path / "new.jsonl")
    old_store.append("user", "old")
    new_store.append("user", "new")
    (tmp_path / "note.txt").write_text("ignore me", encoding="utf-8")

    old_path = tmp_path / "old.jsonl"
    new_path = tmp_path / "new.jsonl"
    os.utime(old_path, (1000, 1000))
    os.utime(new_path, (2000, 2000))

    assert list_session_files(tmp_path) == [new_path, old_path]


def test_inspect_session_file_returns_counts_and_latest_preview(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("user", "hello")
    store.append("assistant", "hi there")
    store.write_summary("summary")

    info = inspect_session_file(store.path)

    assert info.entry_count == 2
    assert info.role_counts == {"user": 1, "assistant": 1}
    assert info.latest_role == "assistant"
    assert info.latest_preview == "hi there"
    assert info.summary_exists is True


def test_filter_session_entries_supports_role_and_limit(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("user", "first")
    store.append("assistant", "answer")
    store.append("user", "second")

    entries = filter_session_entries(store.read_entries(), role="user", limit=1)

    assert [entry.content for entry in entries] == ["second"]


def test_format_session_entry_can_include_metadata_and_truncate(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    entry = store.append("tool", "abcdef", tool_name="read_file_tool")

    text = format_session_entry(entry, index=1, max_chars=3, include_metadata=True)

    assert "[1] tool id=" in text
    assert "abc\n[content truncated]" in text
    assert '"tool_name": "read_file_tool"' in text


def test_copy_session_copies_jsonl_and_summary_sidecars(tmp_path: Path) -> None:
    source = JsonlSessionStore(tmp_path / "source.jsonl")
    source.append("user", "hello")
    source.write_summary("summary")
    source.path.with_suffix(".summary.state.json").write_text('{"last_summarized_entry_id": "abc"}\n', encoding="utf-8")

    target = tmp_path / "target.jsonl"
    copy_session(source.path, target)

    copied = JsonlSessionStore(target)
    assert [entry.content for entry in copied.read_entries()] == ["hello"]
    assert copied.read_summary() == "summary"
    assert target.with_suffix(".summary.state.json").read_text(encoding="utf-8").strip() == '{"last_summarized_entry_id": "abc"}'


def test_copy_session_rejects_existing_target_without_overwrite(tmp_path: Path) -> None:
    source = JsonlSessionStore(tmp_path / "source.jsonl")
    source.append("user", "hello")
    target = tmp_path / "target.jsonl"
    target.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="target already exists"):
        copy_session(source.path, target)


def test_fork_session_can_include_selected_entry_by_index(tmp_path: Path) -> None:
    source = JsonlSessionStore(tmp_path / "source.jsonl")
    source.append("user", "first")
    source.append("assistant", "answer")
    source.append("user", "second")

    target = tmp_path / "fork.jsonl"
    fork_session(source.path, target, entry_index=2)

    forked = JsonlSessionStore(target)
    assert [entry.content for entry in forked.read_entries()] == ["first", "answer"]


def test_fork_session_can_stop_before_selected_entry(tmp_path: Path) -> None:
    source = JsonlSessionStore(tmp_path / "source.jsonl")
    source.append("user", "first")
    second = source.append("assistant", "answer")
    source.append("user", "second")

    target = tmp_path / "fork.jsonl"
    fork_session(source.path, target, entry_id=second.id, position="before")

    forked = JsonlSessionStore(target)
    assert [entry.content for entry in forked.read_entries()] == ["first"]


def test_fork_session_does_not_copy_summary_by_default(tmp_path: Path) -> None:
    source = JsonlSessionStore(tmp_path / "source.jsonl")
    source.append("user", "first")
    source.write_summary("future summary")

    target = tmp_path / "fork.jsonl"
    fork_session(source.path, target)

    assert JsonlSessionStore(target).read_summary() == ""


def test_active_session_pointer_defaults_and_can_be_set(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    session = JsonlSessionStore(sessions_dir / "custom.jsonl")
    session.append("user", "hello")

    assert get_active_session_path(sessions_dir) == sessions_dir / "default.jsonl"

    active = set_active_session_path(session.path, sessions_dir)

    assert active == session.path
    assert get_active_session_path(sessions_dir) == session.path


def test_format_session_markdown_includes_entries_summary_and_metadata(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.write_summary("project summary")
    entry = store.append("assistant", "final answer", tool_call_count=0, tool_calls=[])

    markdown = format_session_markdown(
        [entry],
        title="Demo Export",
        summary=store.read_summary(),
        include_metadata=True,
    )

    assert "# Demo Export" in markdown
    assert "## Summary" in markdown
    assert "project summary" in markdown
    assert "### 1. assistant" in markdown
    assert "final answer" in markdown
    assert '"tool_call_count": 0' in markdown


def test_export_session_to_markdown_supports_role_limit_and_no_summary(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("user", "first")
    store.append("assistant", "answer")
    store.append("user", "second")
    store.write_summary("hidden summary")

    target = tmp_path / "export.md"
    export_session_to_markdown(
        store.path,
        target,
        role="user",
        limit=1,
        include_summary=False,
        include_metadata=False,
    )

    markdown = target.read_text(encoding="utf-8")
    assert "hidden summary" not in markdown
    assert "first" not in markdown
    assert "answer" not in markdown
    assert "second" in markdown
    assert "Metadata:" not in markdown


def test_export_session_to_markdown_rejects_existing_target_without_overwrite(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("user", "hello")
    target = tmp_path / "export.md"
    target.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="target already exists"):
        export_session_to_markdown(store.path, target)
