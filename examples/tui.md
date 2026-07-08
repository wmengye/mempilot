# Textual TUI

Start the full-screen terminal UI:

```powershell
python -m pi_python_lite tui
```

Use project RAG:

```powershell
python -m pi_python_lite tui --project-rag `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

The bottom input sends normal prompts through `ask --stream`.

Useful commands:

```text
/help
/session
/runs
/policy
/project-search <query>
/project-index --dry-run
/doc-search <query>
/doc-index <path>
/clear
/exit
```

The right panel shows safe runtime status:

- selected model and base URL source
- whether an API key is present
- memory/RAG settings
- embedding provider and dimension
- tool permission policy
- latest run id
