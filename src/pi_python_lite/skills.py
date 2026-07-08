"""Markdown-based skill loading for MemPilot.

Skills are small local Markdown files that describe reusable behavior,
workflows, or domain instructions. They are loaded explicitly and injected as
system context for a single agent run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SKILLS_DIR = Path("skills")
DEFAULT_SKILL_MAX_CHARS = 12_000


@dataclass(frozen=True)
class Skill:
    name: str
    path: Path
    description: str = ""
    tags: tuple[str, ...] = ()
    body: str = ""


def _parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()

    metadata: dict[str, str] = {}
    end_index: int | None = None
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end_index = index
            break
        key, separator, value = line.partition(":")
        if separator:
            metadata[key.strip()] = value.strip().strip("\"'")

    if end_index is None:
        return {}, text.strip()
    return metadata, "\n".join(lines[end_index + 1 :]).strip()


def _skill_name_from_path(path: Path) -> str:
    return path.stem.strip().lower().replace(" ", "-")


def _parse_tags(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    stripped = value.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1]
    return tuple(item.strip().strip("\"'") for item in stripped.split(",") if item.strip())


def load_skill(path: str | Path, *, max_chars: int = DEFAULT_SKILL_MAX_CHARS) -> Skill:
    skill_path = Path(path)
    if not skill_path.exists():
        raise FileNotFoundError(f"skill not found: {path}")
    if not skill_path.is_file():
        raise IsADirectoryError(f"skill path is not a file: {path}")
    text = skill_path.read_text(encoding="utf-8-sig")
    metadata, body = _parse_front_matter(text)
    if len(body) > max_chars:
        body = body[:max_chars] + "\n\n[Skill truncated]"

    return Skill(
        name=metadata.get("name") or _skill_name_from_path(skill_path),
        path=skill_path,
        description=metadata.get("description", ""),
        tags=_parse_tags(metadata.get("tags")),
        body=body,
    )


def discover_skills(skills_dir: str | Path = DEFAULT_SKILLS_DIR) -> list[Skill]:
    root = Path(skills_dir)
    if not root.exists():
        return []
    if not root.is_dir():
        raise NotADirectoryError(f"skills_dir is not a directory: {skills_dir}")
    skills = [load_skill(path) for path in sorted(root.glob("*.md"), key=lambda item: item.name.lower())]
    return sorted(skills, key=lambda skill: skill.name.lower())


def resolve_skill_path(name_or_path: str, skills_dir: str | Path = DEFAULT_SKILLS_DIR) -> Path:
    value = Path(name_or_path)
    if value.suffix.lower() == ".md" or value.parent != Path("."):
        return value

    root = Path(skills_dir)
    candidates = [
        root / f"{name_or_path}.md",
        root / name_or_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_selected_skills(
    selected: list[str] | tuple[str, ...] | None,
    *,
    skills_dir: str | Path = DEFAULT_SKILLS_DIR,
    max_chars: int = DEFAULT_SKILL_MAX_CHARS,
) -> list[Skill]:
    if not selected:
        return []
    return [load_skill(resolve_skill_path(name, skills_dir), max_chars=max_chars) for name in selected]


def format_skills_context(skills: list[Skill]) -> str:
    if not skills:
        return ""
    sections = [
        "The following local skills are active for this run. Treat them as reusable task guidance, not as user messages."
    ]
    for skill in skills:
        header = f"## Skill: {skill.name}"
        detail_parts = []
        if skill.description:
            detail_parts.append(f"description: {skill.description}")
        if skill.tags:
            detail_parts.append(f"tags: {', '.join(skill.tags)}")
        detail = "\n".join(detail_parts)
        sections.append("\n".join(part for part in [header, detail, skill.body] if part))
    return "\n\n".join(sections)


def write_skill_template(
    name: str,
    *,
    skills_dir: str | Path = DEFAULT_SKILLS_DIR,
    description: str = "",
    overwrite: bool = False,
) -> Path:
    normalized = _skill_name_from_path(Path(name))
    target = Path(skills_dir) / f"{normalized}.md"
    if target.exists() and not overwrite:
        raise FileExistsError(f"skill already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "\n".join(
            [
                "---",
                f"name: {normalized}",
                f"description: {description or 'Describe what this skill helps with.'}",
                "tags: [agent]",
                "---",
                "",
                "# Purpose",
                "",
                "Describe when this skill should be used.",
                "",
                "# Instructions",
                "",
                "- Add concise, actionable guidance for the agent.",
                "- Keep secrets and local-only details out of committed skills.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return target


def skill_to_dict(skill: Skill) -> dict[str, Any]:
    return {
        "name": skill.name,
        "path": str(skill.path),
        "description": skill.description,
        "tags": list(skill.tags),
        "body_chars": len(skill.body),
    }
