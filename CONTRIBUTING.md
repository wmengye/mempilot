# Contributing

Thanks for taking a look at MemPilot.

## Local Setup

```powershell
python -m pip install -e ".[dev]"
```

Optional Milvus support:

```powershell
python -m pip install -e ".[dev,rag]"
```

## Checks

Run these before opening a pull request:

```powershell
ruff check .
pytest
python -m compileall src tests
```

## Secrets

Keep secrets in `.env` and never commit local runtime state such as sessions,
run records, Milvus databases, or `.pi-python-lite/`.

## Scope

MemPilot is currently a local prototype. Contributions should keep changes
small, tested, and aligned with the existing CLI-first workflow.
