from pathlib import Path

import pytest

from pi_python_lite.skills import (
    discover_skills,
    format_skills_context,
    load_selected_skills,
    load_skill,
    resolve_skill_path,
    write_skill_template,
)


def test_load_skill_parses_front_matter(tmp_path: Path) -> None:
    path = tmp_path / "python-coding.md"
    path.write_text(
        """---
name: python-coding
description: Python implementation guidance.
tags: [python, coding]
---

# Instructions

Write clear Python.
""",
        encoding="utf-8",
    )

    skill = load_skill(path)

    assert skill.name == "python-coding"
    assert skill.description == "Python implementation guidance."
    assert skill.tags == ("python", "coding")
    assert "Write clear Python." in skill.body


def test_discover_and_load_selected_skills(tmp_path: Path) -> None:
    (tmp_path / "one.md").write_text("---\nname: one\n---\nOne body", encoding="utf-8")
    (tmp_path / "two.md").write_text("---\nname: two\n---\nTwo body", encoding="utf-8")

    assert [skill.name for skill in discover_skills(tmp_path)] == ["one", "two"]
    assert resolve_skill_path("one", tmp_path) == tmp_path / "one.md"
    assert [skill.name for skill in load_selected_skills(["two"], skills_dir=tmp_path)] == ["two"]


def test_format_skills_context_includes_multiple_skills(tmp_path: Path) -> None:
    (tmp_path / "one.md").write_text("---\nname: one\ndescription: First\n---\nDo one.", encoding="utf-8")
    (tmp_path / "two.md").write_text("---\nname: two\n---\nDo two.", encoding="utf-8")
    skills = load_selected_skills(["one", "two"], skills_dir=tmp_path)

    context = format_skills_context(skills)

    assert "Skill: one" in context
    assert "description: First" in context
    assert "Do two." in context


def test_write_skill_template_refuses_existing_file(tmp_path: Path) -> None:
    path = write_skill_template("demo skill", skills_dir=tmp_path, description="Demo")

    assert path == tmp_path / "demo-skill.md"
    assert "description: Demo" in path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_skill_template("demo skill", skills_dir=tmp_path)
