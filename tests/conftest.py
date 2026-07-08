import pytest


@pytest.fixture(autouse=True)
def clear_langsmith_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests from accidentally sending traces because of local env vars."""
    for name in [
        "LANGSMITH_TRACING",
        "LANGSMITH_PROJECT",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_API_KEY",
    ]:
        monkeypatch.delenv(name, raising=False)
