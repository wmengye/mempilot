"""摘要记忆自动压缩测试。"""

from pi_python_lite.session import JsonlSessionStore
from pi_python_lite.summary import (
    SummaryCompressionState,
    compress_summary_if_needed,
    read_summary_state,
    select_entries_for_summary,
    summary_state_path,
)


def test_select_entries_for_summary_keeps_recent_window(tmp_path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    for index in range(6):
        store.append("user", f"message {index}")

    selected = select_entries_for_summary(
        store.read_entries(),
        threshold=4,
        keep_recent=2,
    )

    assert [entry.content for entry in selected] == ["message 0", "message 1", "message 2", "message 3"]


def test_select_entries_for_summary_skips_already_summarized_entries(tmp_path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    entries = [store.append("user", f"message {index}") for index in range(8)]

    selected = select_entries_for_summary(
        store.read_entries(),
        threshold=4,
        keep_recent=2,
        state=SummaryCompressionState(last_summarized_entry_id=entries[3].id),
    )

    assert [entry.content for entry in selected] == ["message 4", "message 5"]


def test_compress_summary_if_needed_writes_summary_and_state(tmp_path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    for index in range(6):
        store.append("user", f"message {index}")

    result = compress_summary_if_needed(
        store,
        threshold=4,
        keep_recent=2,
        summarize_fn=lambda previous, history: f"previous={previous or 'empty'}\n{history}",
    )

    assert result.status == "compressed"
    assert result.summarized_count == 4
    assert "message 0" in store.read_summary()
    assert "message 3" in store.read_summary()
    assert "message 4" not in store.read_summary()
    assert summary_state_path(store).exists()
    assert read_summary_state(store).last_summarized_entry_id == result.last_summarized_entry_id


def test_compress_summary_if_needed_is_incremental(tmp_path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    for index in range(6):
        store.append("user", f"message {index}")

    first = compress_summary_if_needed(
        store,
        threshold=4,
        keep_recent=2,
        summarize_fn=lambda _previous, history: f"first\n{history}",
    )
    store.append("assistant", "message 6")
    store.append("user", "message 7")

    second = compress_summary_if_needed(
        store,
        threshold=4,
        keep_recent=2,
        summarize_fn=lambda previous, history: f"{previous}\nsecond\n{history}",
    )

    assert first.summarized_count == 4
    assert second.summarized_count == 2
    assert "message 4" in store.read_summary()
    assert "message 5" in store.read_summary()
    assert "message 6" not in store.read_summary()
    assert "message 7" not in store.read_summary()


def test_compress_summary_if_needed_skips_below_threshold(tmp_path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("user", "message 0")
    store.append("assistant", "message 1")

    result = compress_summary_if_needed(
        store,
        threshold=4,
        keep_recent=2,
        summarize_fn=lambda _previous, _history: "should not run",
    )

    assert result.status == "skipped"
    assert result.summarized_count == 0
    assert store.read_summary() == ""
