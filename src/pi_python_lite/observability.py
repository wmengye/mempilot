"""Observability integration helpers.

LangSmith uses environment variables for LangChain/LangGraph tracing. This
module bridges non-secret project config into those environment variables while
leaving secrets in `.env`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from .config import PiPythonLiteConfig, load_config


@dataclass(frozen=True)
class LangSmithStatus:
    tracing: bool
    project: str | None
    endpoint: str | None
    api_key_present: bool


def _bool_env(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def configure_langsmith(config: PiPythonLiteConfig | None = None) -> LangSmithStatus:
    """Apply LangSmith config to environment variables used by LangChain."""
    load_dotenv()
    selected = config or load_config()

    if selected.langsmith_tracing is not None:
        os.environ["LANGSMITH_TRACING"] = "true" if selected.langsmith_tracing else "false"
    if selected.langsmith_project:
        os.environ["LANGSMITH_PROJECT"] = selected.langsmith_project
    if selected.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = selected.langsmith_endpoint

    return get_langsmith_status()


def get_langsmith_status() -> LangSmithStatus:
    """Read effective LangSmith tracing state from environment variables."""
    return LangSmithStatus(
        tracing=_bool_env(os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2")),
        project=os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT"),
        endpoint=os.getenv("LANGSMITH_ENDPOINT"),
        api_key_present=bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")),
    )
