# Skills

MemPilot skills are local Markdown files that describe reusable task guidance.
They are loaded explicitly and injected into the agent context for a single run.

Skills are useful for:

- coding style guidance
- review checklists
- RAG debugging workflows
- project-specific operating procedures
- repeatable prompt patterns that should not live in one large system prompt

## Skill Format

Skills are Markdown files with optional front matter:

```markdown
---
name: python-coding
description: Practical guidance for implementing Python code.
tags: [python, coding]
---

# Purpose

Use this skill when implementing Python code.

# Instructions

- Prefer readable code.
- Explain complexity for algorithms.
- Follow the local project style.
```

## Commands

List skills:

```powershell
python -m pi_python_lite skills-list
```

Show one skill:

```powershell
python -m pi_python_lite skills-show python-coding
```

Create a new skill template:

```powershell
python -m pi_python_lite skills-init api-design --description "API design workflow"
```

Use skills for one run:

```powershell
python -m pi_python_lite ask --stream --skill python-coding "Write a clean Python solution."
```

Use multiple skills:

```powershell
python -m pi_python_lite ask --stream --skill python-coding,rag-debug "Debug this retrieval issue."
```

Use skills in chat or TUI:

```powershell
python -m pi_python_lite chat --skill python-coding
python -m pi_python_lite tui --skill rag-debug
```

## Config Defaults

Non-secret defaults can be stored in `.pi-python-lite/config.json`:

```json
{
  "skills_dir": "skills",
  "skills": ["python-coding"]
}
```

## Safety

Treat committed skills as trusted project instructions. Avoid putting secrets,
private local paths, or machine-specific credentials into skill files.
