import os

from pi_python_lite.config import PiPythonLiteConfig
from pi_python_lite.observability import configure_langsmith, get_langsmith_status


def test_configure_langsmith_applies_non_secret_config(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")

    status = configure_langsmith(
        PiPythonLiteConfig(
            langsmith_tracing=True,
            langsmith_project="pi-python-lite",
            langsmith_endpoint="https://api.smith.langchain.com",
        )
    )

    assert status.tracing is True
    assert status.project == "pi-python-lite"
    assert status.endpoint == "https://api.smith.langchain.com"
    assert status.api_key_present is True
    assert os.environ["LANGSMITH_TRACING"] == "true"


def test_get_langsmith_status_supports_legacy_langchain_env(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGCHAIN_PROJECT", "legacy-project")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "legacy-key")

    status = get_langsmith_status()

    assert status.tracing is True
    assert status.project == "legacy-project"
    assert status.api_key_present is True
