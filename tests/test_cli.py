"""CLI 辅助逻辑测试。"""

from pathlib import Path

from pi_python_lite.cli import (
    _append_tool_traces,
    _chat_help_text,
    _default_embedding_dimension,
    _default_embedding_provider,
    _default_memory_collection,
    _default_memory_limit,
    _default_memory_uri,
    _default_mcp_enabled,
    _default_skills,
    _default_skills_dir,
    _default_session_path,
    _default_summary_threshold,
    _policy_permission_callback,
    _latest_run_id_after,
    _tool_trace_summaries,
    _tool_policy_from_options,
    _safe_print_text,
    run_replay_command,
)
from pi_python_lite.config import PiPythonLiteConfig, write_config
from pi_python_lite.graph import ToolTrace
from pi_python_lite.run_history import RunRecord, write_run_record
from pi_python_lite.session import JsonlSessionStore, set_active_session_path
from pi_python_lite.tools import TOOL_DEFINITIONS


def test_append_tool_traces_writes_tool_entries(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")

    _append_tool_traces(
        store,
        [
            ToolTrace(
                name="get_weather_tool",
                args={"location": "Tokyo"},
                result="weather result",
                permission=None,
            ),
            ToolTrace(
                name="run_bash_tool",
                args={"command": "python --version"},
                result="[tool denied] user denied permission for run_bash_tool",
                permission="deny",
            ),
        ],
    )

    entries = store.read_entries()
    assert [entry.role for entry in entries] == ["tool", "tool"]
    assert [entry.content for entry in entries] == [
        "weather result",
        "[tool denied] user denied permission for run_bash_tool",
    ]
    assert entries[0].metadata == {
        "tool_name": "get_weather_tool",
        "args": {"location": "Tokyo"},
        "permission": None,
        "sequence": 1,
    }
    assert entries[1].metadata == {
        "tool_name": "run_bash_tool",
        "args": {"command": "python --version"},
        "permission": "deny",
        "sequence": 2,
    }


def test_tool_trace_summaries_can_be_saved_on_assistant_entry(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    summaries = _tool_trace_summaries(
        [
            ToolTrace(
                name="get_weather_tool",
                args={"location": "安庆"},
                result="weather result",
                permission=None,
            )
        ]
    )

    store.append("assistant", "final answer", tool_call_count=len(summaries), tool_calls=summaries)

    entry = store.read_entries()[0]
    assert entry.role == "assistant"
    assert entry.metadata == {
        "tool_call_count": 1,
        "tool_calls": [
            {
                "tool_name": "get_weather_tool",
                "args": {"location": "安庆"},
                "permission": None,
                "sequence": 1,
            }
        ],
    }


def test_tool_trace_summaries_supports_no_tool_calls(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    summaries = _tool_trace_summaries([])

    store.append("assistant", "final answer", tool_call_count=len(summaries), tool_calls=summaries)

    assert store.read_entries()[0].metadata == {
        "tool_call_count": 0,
        "tool_calls": [],
    }


def test_default_memory_uri_is_string_not_path() -> None:
    assert isinstance(_default_memory_uri(), str)


def test_default_session_path_uses_active_session_pointer(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store = JsonlSessionStore(".pi-python-lite/sessions/custom.jsonl")
    store.append("user", "hello")
    set_active_session_path(store.path, ".pi-python-lite/sessions")

    assert _default_session_path() == store.path


def test_cli_defaults_read_project_config(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    write_config(
        PiPythonLiteConfig(
            memory_limit=8,
            memory_uri="http://localhost:19530",
            memory_collection="custom_collection",
            embedding_provider="qwen",
            embedding_dimension=1024,
        summary_threshold=12,
        mcp_enabled=True,
        skills_dir="custom-skills",
        skills=["python-coding"],
    )
    )

    assert _default_memory_limit() == 8
    assert _default_memory_uri() == "http://localhost:19530"
    assert _default_memory_collection() == "custom_collection"
    assert _default_embedding_provider() == "qwen"
    assert _default_embedding_dimension() == 1024
    assert _default_summary_threshold() == 12
    assert _default_mcp_enabled() is True
    assert _default_skills_dir() == "custom-skills"
    assert _default_skills() == "python-coding"


def test_tool_policy_options_build_policy() -> None:
    policy = _tool_policy_from_options(
        tool_policy="ask",
        tool_write_policy="auto",
        tool_command_policy="deny",
        tool_destructive_policy=None,
        tool_allow="edit_file_tool",
        tool_deny="run_bash_tool",
    )

    assert policy.default == "ask"
    assert policy.write == "auto"
    assert policy.command == "deny"
    assert policy.allow == frozenset({"edit_file_tool"})
    assert policy.deny == frozenset({"run_bash_tool"})


def test_policy_permission_callback_auto_allows_and_denies() -> None:
    definitions = {definition.name: definition for definition in TOOL_DEFINITIONS}
    policy = _tool_policy_from_options(
        tool_policy="ask",
        tool_write_policy="auto",
        tool_command_policy="deny",
        tool_destructive_policy=None,
        tool_allow=None,
        tool_deny=None,
    )
    callback = _policy_permission_callback(policy)

    assert callback(definitions["write_file_tool"], {"path": "x", "content": "y"}) == "allow"
    assert callback(definitions["run_bash_tool"], {"command": "echo x"}) == "deny_by_policy"


def test_chat_help_text_lists_core_commands() -> None:
    help_text = _chat_help_text()

    assert "/exit" in help_text
    assert "/session" in help_text
    assert "/project-search <query>" in help_text


def test_safe_print_text_handles_unicode(monkeypatch) -> None:
    written = []

    class FakeFile:
        encoding = "gbk"

        def write(self, text):
            written.append(text)

    monkeypatch.setattr("pi_python_lite.cli.console.file", FakeFile())

    _safe_print_text("ok ✅")

    assert written == ["ok ?\n"]


def test_latest_run_id_after_returns_newest_matching_run(tmp_path: Path) -> None:
    old = RunRecord(
        id="old",
        timestamp=1.0,
        status="success",
        prompt="old",
        answer="old",
        session="session.jsonl",
        duration_ms=1,
        options={},
        summary={},
        rag={},
        auto_index={},
        langsmith={},
        tool_calls=[],
        error=None,
    )
    new = RunRecord(**{**old.__dict__, "id": "new", "timestamp": 3.0, "prompt": "new"})
    write_run_record(old, tmp_path)
    write_run_record(new, tmp_path)

    assert _latest_run_id_after(2.0, tmp_path) == "new"
    assert _latest_run_id_after(4.0, tmp_path) is None


def test_run_replay_uses_recorded_options(tmp_path: Path, monkeypatch) -> None:
    record = RunRecord(
        id="20260707-010203-replay",
        timestamp=1.0,
        status="success",
        prompt="repeat this",
        answer="done",
        session="original.jsonl",
        duration_ms=10,
        options={
            "session": "original.jsonl",
            "memory_limit": 3,
            "rag": True,
            "rag_limit": 2,
            "memory_uri": "http://localhost:19530",
            "memory_collection": "memory_collection",
            "embedding_provider": "hash",
            "embedding_dimension": 64,
            "rag_kind": "project",
            "project_rag": True,
            "project_rag_limit": 5,
            "rag_auto_index": True,
            "rag_index_kind": "debug",
            "rag_dedupe": False,
            "rag_index_tools": True,
            "rag_index_chunk_size": 120,
            "rag_index_chunk_overlap": 12,
            "auto_summary": False,
            "summary_threshold": 9,
            "summary_keep_recent": 4,
            "summary_force": True,
            "tool_policy": "deny",
            "tool_write_policy": "auto",
            "tool_command_policy": "ask",
            "tool_destructive_policy": "deny",
            "tool_allow": ["edit_file_tool"],
            "tool_deny": ["run_bash_tool"],
        },
        summary={"result": None, "error": None},
        rag={"enabled": True, "context_loaded": False, "context": "", "error": None},
        auto_index={"enabled": True, "indexed_count": 0, "error": None},
        langsmith={},
        tool_calls=[],
        error=None,
    )
    write_run_record(record, tmp_path)
    calls = []

    def fake_ask(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr("pi_python_lite.cli.ask", fake_ask)

    run_replay_command("20260707-010203-replay", runs_dir=tmp_path, replay_session=None, debug=False, dry_run=False)

    assert calls == [
        (
            ("repeat this",),
            {
                "session": Path("original.jsonl"),
                "debug": False,
                "memory_limit": 3,
                "rag": True,
                "rag_limit": 2,
                "memory_uri": "http://localhost:19530",
                "memory_collection": "memory_collection",
                "embedding_provider": "hash",
                "embedding_dimension": 64,
                "rag_kind": "project",
                "project_rag": True,
                "project_rag_limit": 5,
                "rag_auto_index": True,
                "rag_index_kind": "debug",
                "rag_dedupe": False,
                "rag_index_tools": True,
                "rag_index_chunk_size": 120,
                "rag_index_chunk_overlap": 12,
                "auto_summary": False,
                "summary_threshold": 9,
                "summary_keep_recent": 4,
                "summary_force": True,
                "tool_policy": "deny",
                "tool_write_policy": "auto",
                "tool_command_policy": "ask",
                "tool_destructive_policy": "deny",
                "tool_allow": "edit_file_tool",
                "tool_deny": "run_bash_tool",
                "mcp": False,
                "skills_dir": "skills",
                "skills": None,
            },
        )
    ]
