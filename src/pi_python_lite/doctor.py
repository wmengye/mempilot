"""Local health checks for pi-python-lite.

Doctor answers "can this machine run the project right now?". It intentionally
does not collect execution traces; LangSmith covers run-time observability.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from .config import DEFAULT_CONFIG_PATH, PiPythonLiteConfig, load_config
from .memory import DEFAULT_COLLECTION, DEFAULT_RAG_LIMIT, create_embedding_provider
from .observability import configure_langsmith
from .session import get_active_session_path
from .skills import DEFAULT_SKILLS_DIR, discover_skills
from .tool_policy import policy_from_config
from .tools import TOOL_DEFINITIONS


DoctorStatus = Literal["ok", "warn", "error"]


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    status: DoctorStatus
    detail: str


def _present(value: str | None) -> str:
    return "present" if value else "missing"


def _add(checks: list[DoctorCheck], name: str, status: DoctorStatus, detail: str) -> None:
    checks.append(DoctorCheck(name=name, status=status, detail=detail))


def _dependency_installed(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _check_milvus(
    checks: list[DoctorCheck],
    *,
    memory_uri: str,
    collection: str,
    embedding_provider: str,
    embedding_dimension: int | None,
) -> None:
    if not _dependency_installed("pymilvus"):
        _add(checks, "pymilvus", "warn", "not installed; install with: pip install -e .[rag]")
        return
    _add(checks, "pymilvus", "ok", "installed")

    try:
        provider = create_embedding_provider(embedding_provider, dimension=embedding_dimension)
        from pymilvus import MilvusClient

        client = MilvusClient(uri=memory_uri)
        exists = client.has_collection(collection)
        detail = f"connected uri={memory_uri} collection={collection} exists={exists} dim={provider.dimension}"
        _add(checks, "milvus", "ok" if exists else "warn", detail)
    except Exception as exc:
        _add(checks, "milvus", "error", f"{type(exc).__name__}: {exc}")


def run_doctor(*, check_milvus: bool = False) -> list[DoctorCheck]:
    """Run local health checks."""
    load_dotenv()
    checks: list[DoctorCheck] = []
    cwd = Path.cwd()
    _add(checks, "cwd", "ok", str(cwd))

    env_path = cwd / ".env"
    _add(checks, ".env", "ok" if env_path.exists() else "warn", str(env_path) if env_path.exists() else "not found")
    _add(checks, "OPENAI_API_KEY", "ok" if os.getenv("OPENAI_API_KEY") else "warn", _present(os.getenv("OPENAI_API_KEY")))
    _add(checks, "DEEPSEEK_API_KEY", "ok" if os.getenv("DEEPSEEK_API_KEY") else "warn", _present(os.getenv("DEEPSEEK_API_KEY")))
    _add(checks, "DASHSCOPE_API_KEY", "ok" if os.getenv("DASHSCOPE_API_KEY") else "warn", _present(os.getenv("DASHSCOPE_API_KEY")))
    _add(checks, "LANGSMITH_API_KEY", "ok" if os.getenv("LANGSMITH_API_KEY") else "warn", _present(os.getenv("LANGSMITH_API_KEY")))

    try:
        config = load_config()
        _add(checks, "config", "ok" if DEFAULT_CONFIG_PATH.exists() else "warn", str(DEFAULT_CONFIG_PATH) if DEFAULT_CONFIG_PATH.exists() else "not found; defaults will be used")
    except Exception as exc:
        config = PiPythonLiteConfig()
        _add(checks, "config", "error", f"{type(exc).__name__}: {exc}")

    model = config.model or os.getenv("OPENAI_MODEL") or os.getenv("DEEPSEEK_MODEL") or "gpt-4o-mini"
    base_url = config.base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL") or "-"
    _add(checks, "model", "ok", f"{model} @ {base_url}")

    session_path = get_active_session_path(Path(".pi-python-lite") / "sessions")
    _add(checks, "active_session", "ok" if session_path.exists() else "warn", str(session_path) if session_path.exists() else f"{session_path} not found yet")
    summary_path = session_path.with_suffix(".summary.md")
    _add(checks, "summary", "ok" if summary_path.exists() else "warn", str(summary_path) if summary_path.exists() else "not found yet")

    memory_uri = config.memory_uri or str(Path(".pi-python-lite") / "memory.db")
    collection = config.memory_collection or DEFAULT_COLLECTION
    embedding_provider = config.embedding_provider or "openai"
    embedding_dimension = config.embedding_dimension
    rag_limit = config.rag_limit or DEFAULT_RAG_LIMIT
    _add(
        checks,
        "memory_config",
        "ok",
        f"uri={memory_uri} collection={collection} embedding={embedding_provider} dim={embedding_dimension or '-'} rag_limit={rag_limit}",
    )

    langsmith = configure_langsmith(config)
    langsmith_status: DoctorStatus = "ok" if (not langsmith.tracing or langsmith.api_key_present) else "warn"
    _add(
        checks,
        "langsmith",
        langsmith_status,
        f"tracing={langsmith.tracing} project={langsmith.project or '-'} api_key={_present(os.getenv('LANGSMITH_API_KEY') or os.getenv('LANGCHAIN_API_KEY'))}",
    )

    tool_names = [definition.name for definition in TOOL_DEFINITIONS]
    dangerous = [definition.name for definition in TOOL_DEFINITIONS if definition.danger_level in {"write", "command", "destructive"}]
    _add(checks, "tools", "ok", f"registered={len(tool_names)} dangerous={','.join(dangerous) or '-'}")
    policy = policy_from_config(config)
    _add(
        checks,
        "tool_policy",
        "ok",
        f"default={policy.default} write={policy.write or '-'} command={policy.command or '-'} destructive={policy.destructive or '-'} allow={','.join(sorted(policy.allow)) or '-'} deny={','.join(sorted(policy.deny)) or '-'}",
    )
    _add(
        checks,
        "mcp",
        "ok" if config.mcp_servers else "warn",
        f"enabled={bool(config.mcp_enabled)} servers={len(config.mcp_servers or [])}; use mcp-tools to test discovery",
    )
    skills_dir = config.skills_dir or str(DEFAULT_SKILLS_DIR)
    try:
        skills = discover_skills(skills_dir)
        _add(
            checks,
            "skills",
            "ok" if skills else "warn",
            f"dir={skills_dir} discovered={len(skills)} defaults={','.join(config.skills or []) or '-'}",
        )
    except Exception as exc:
        _add(checks, "skills", "error", f"{type(exc).__name__}: {exc}")

    if check_milvus:
        _check_milvus(
            checks,
            memory_uri=memory_uri,
            collection=collection,
            embedding_provider=embedding_provider,
            embedding_dimension=embedding_dimension,
        )
    else:
        _add(checks, "milvus", "warn", "skipped; pass --check-milvus to test connection")

    return checks


def doctor_exit_code(checks: list[DoctorCheck]) -> int:
    """Return non-zero only for hard errors."""
    return 1 if any(check.status == "error" for check in checks) else 0
