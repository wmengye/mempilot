# GitHub Publish Guide

This repository is prepared for a public GitHub release.

## 1. Configure Git Identity

Set your Git identity once:

```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Or set it only for this repository:

```powershell
git config user.name "Your Name"
git config user.email "you@example.com"
```

## 2. Create The First Commit

```powershell
git commit -m "Initial public MemPilot release"
```

## 3. Create A GitHub Repository

Create an empty repository on GitHub named:

```text
mempilot
```

Do not initialize it with README, license, or `.gitignore`; this repository
already contains those files.

## 4. Push

Replace `<your-github-name>` with your GitHub username:

```powershell
git remote add origin https://github.com/<your-github-name>/mempilot.git
git push -u origin main
```

## 5. Check CI

After pushing, open the repository's Actions tab. The CI workflow should run:

- `ruff check .`
- `pytest`
- `python -m compileall src tests`

## Public Safety Checklist

Before pushing, verify:

```powershell
git status --short --ignored
git check-ignore -v .env .pi-python-lite/config.json tmp/fork.jsonl
```

The sensitive/local files should appear as ignored.
