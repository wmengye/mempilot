from pathlib import Path

from pi_python_lite.run_history import (
    RunRecord,
    format_run_record,
    list_run_records,
    read_run_record,
    write_run_record,
)


def _record(run_id: str = "20260707-010203-abcdef12") -> RunRecord:
    return RunRecord(
        id=run_id,
        timestamp=1.0,
        status="success",
        prompt="hello",
        answer="world",
        session="session.jsonl",
        duration_ms=123,
        options={"memory_limit": 4, "rag": False},
        summary={"result": None, "error": None},
        rag={"enabled": False, "context_loaded": False, "context": "", "error": None},
        auto_index={"enabled": False, "indexed_count": 0, "error": None},
        langsmith={"tracing": False},
        tool_calls=[],
        error=None,
    )


def test_write_read_and_list_run_records(tmp_path: Path) -> None:
    first = _record("20260707-010203-first")
    second = RunRecord(**{**first.__dict__, "id": "20260707-010204-second", "timestamp": 2.0, "prompt": "newer prompt"})

    first_path = write_run_record(first, tmp_path)
    write_run_record(second, tmp_path)

    assert first_path == tmp_path / "20260707-010203-first.json"
    assert read_run_record("20260707-010203-first", tmp_path) == first
    assert read_run_record(first_path, tmp_path) == first

    listed = list_run_records(tmp_path)
    assert [info.id for info in listed] == ["20260707-010204-second", "20260707-010203-first"]
    assert listed[0].prompt_preview == "newer prompt"
    assert listed[0].tool_call_count == 0


def test_format_run_record_truncates_prompt_and_answer() -> None:
    record = RunRecord(**{**_record().__dict__, "prompt": "p" * 20, "answer": "a" * 20})

    formatted = format_run_record(record, max_chars=5)

    assert "ppppp\\n[content truncated]" in formatted
    assert "aaaaa\\n[content truncated]" in formatted
