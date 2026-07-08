from pathlib import Path

from pi_python_lite.config import PiPythonLiteConfig, write_config
from pi_python_lite.doctor import doctor_exit_code, run_doctor
from pi_python_lite.session import JsonlSessionStore, set_active_session_path


def test_run_doctor_reports_local_defaults_without_hard_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    checks = run_doctor()
    by_name = {check.name: check for check in checks}

    assert by_name["cwd"].status == "ok"
    assert by_name["config"].status == "warn"
    assert by_name["milvus"].detail == "skipped; pass --check-milvus to test connection"
    assert doctor_exit_code(checks) == 0


def test_run_doctor_reports_active_session_when_present(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store = JsonlSessionStore(".pi-python-lite/sessions/custom.jsonl")
    store.append("user", "hello")
    set_active_session_path(store.path, ".pi-python-lite/sessions")

    checks = run_doctor()
    by_name = {check.name: check for check in checks}

    assert by_name["active_session"].status == "ok"
    assert "custom.jsonl" in by_name["active_session"].detail


def test_run_doctor_returns_error_for_invalid_config(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = Path(".pi-python-lite/config.json")
    config_path.parent.mkdir(parents=True)
    config_path.write_text("[]", encoding="utf-8")

    checks = run_doctor()
    by_name = {check.name: check for check in checks}

    assert by_name["config"].status == "error"
    assert doctor_exit_code(checks) == 1


def test_run_doctor_warns_when_langsmith_tracing_has_no_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    write_config(PiPythonLiteConfig(langsmith_tracing=True, langsmith_project="demo"))

    checks = run_doctor()
    by_name = {check.name: check for check in checks}

    assert by_name["langsmith"].status == "warn"
    assert "tracing=True" in by_name["langsmith"].detail
    assert "api_key=missing" in by_name["langsmith"].detail
