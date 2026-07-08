# Quickstart

This example runs MemPilot locally with the lightweight CLI path.

## 1. Install

```powershell
python -m pip install -e ".[dev]"
```

Use Milvus features with:

```powershell
python -m pip install -e ".[dev,rag]"
```

## 2. Configure Model Credentials

Copy `.env.example` to `.env`, then set an OpenAI-compatible chat API key.
Do not commit `.env`.

```powershell
Copy-Item .env.example .env
```

Optional non-secret defaults can be generated with:

```powershell
python -m pi_python_lite config-init --overwrite --model gpt-4o-mini
python -m pi_python_lite config-show
```

## 3. Ask Once

```powershell
python -m pi_python_lite ask --stream "Explain what this project does in three bullets."
```

## 4. Start Chat

```powershell
python -m pi_python_lite chat
```

Inside chat:

```text
/help
/session
/runs
/policy
/exit
```

## 5. Run Diagnostics

```powershell
python -m pi_python_lite doctor
python -m pi_python_lite status
```
