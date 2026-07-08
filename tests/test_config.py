import json
from pathlib import Path

import pytest

from pi_python_lite.config import PiPythonLiteConfig, config_from_dict, config_to_dict, load_config, write_config


def test_load_config_returns_empty_config_when_file_is_missing(tmp_path: Path) -> None:
    assert load_config(tmp_path / "missing.json") == PiPythonLiteConfig()


def test_write_and_load_config_round_trip_excludes_unset_values(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    config = PiPythonLiteConfig(
        model="deepseek-chat",
        memory_uri="http://localhost:19530",
        memory_collection="pi_python_lite_memory_qwen_v2",
        embedding_provider="qwen",
        embedding_dimension=1024,
        summary_threshold=30,
        rag_auto_index=True,
        langsmith_tracing=True,
        langsmith_project="pi-python-lite",
        tool_policy="deny",
        tool_command_policy="ask",
        tool_allow=["edit_file_tool"],
        tool_deny=["run_bash_tool"],
        project_root=".",
        project_include=["README.md", "src/**/*.py"],
        project_exclude=[".env", "tmp/**"],
        project_rag=True,
        project_rag_limit=3,
        mcp_enabled=True,
        mcp_servers=[
            {
                "name": "mock",
                "command": "python",
                "args": ["server.py"],
                "danger_level": "safe",
            }
        ],
        skills_dir="skills",
        skills=["python-coding", "rag-debug"],
    )

    write_config(config, path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "base_url" not in raw
    assert raw["model"] == "deepseek-chat"
    assert raw["memory_uri"] == "http://localhost:19530"
    assert raw["langsmith_project"] == "pi-python-lite"
    assert raw["tool_policy"] == "deny"
    assert raw["tool_allow"] == ["edit_file_tool"]
    assert raw["project_rag"] is True
    assert raw["project_rag_limit"] == 3
    assert raw["mcp_enabled"] is True
    assert raw["mcp_servers"][0]["name"] == "mock"
    assert raw["skills_dir"] == "skills"
    assert raw["skills"] == ["python-coding", "rag-debug"]
    assert load_config(path) == config


def test_load_config_accepts_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"memory_uri": "http://localhost:19530"}', encoding="utf-8-sig")

    assert load_config(path).memory_uri == "http://localhost:19530"


def test_write_config_rejects_existing_file_without_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="config already exists"):
        write_config(PiPythonLiteConfig(model="x"), path)


def test_config_from_dict_validates_integer_and_boolean_fields() -> None:
    with pytest.raises(ValueError, match="memory_limit must be a non-negative integer"):
        config_from_dict({"memory_limit": -1})

    with pytest.raises(ValueError, match="rag_auto_index must be a boolean"):
        config_from_dict({"rag_auto_index": "yes"})

    with pytest.raises(ValueError, match="langsmith_tracing must be a boolean"):
        config_from_dict({"langsmith_tracing": "yes"})

    with pytest.raises(ValueError, match="tool_policy must be one of"):
        config_from_dict({"tool_policy": "maybe"})

    with pytest.raises(ValueError, match="tool_allow must be a list of strings"):
        config_from_dict({"tool_allow": "edit_file_tool"})

    with pytest.raises(ValueError, match="project_include must be a list of strings"):
        config_from_dict({"project_include": "src/**/*.py"})

    with pytest.raises(ValueError, match="project_rag_limit must be a positive integer"):
        config_from_dict({"project_rag_limit": 0})

    with pytest.raises(ValueError, match="mcp_enabled must be a boolean"):
        config_from_dict({"mcp_enabled": "yes"})

    with pytest.raises(ValueError, match="mcp_servers must be a list of objects"):
        config_from_dict({"mcp_servers": "server"})

    with pytest.raises(ValueError, match="skills must be a list of strings"):
        config_from_dict({"skills": "python-coding"})


def test_config_to_dict_can_include_missing_values() -> None:
    data = config_to_dict(PiPythonLiteConfig(model="x"), include_none=True)

    assert data["model"] == "x"
    assert data["memory_uri"] is None
