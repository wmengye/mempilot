# MemPilot

MemPilot is a local coding agent prototype with long-term memory, document and
project RAG, tool governance, streaming terminal interfaces, and reproducible
run history.

It explores how a Claude Code-inspired local agent can be built in Python with
LangGraph, Milvus, Textual, and LangSmith.

> Package and module names are currently `pi-python-lite` / `pi_python_lite`.

## Highlights

- LangGraph-based local agent runtime
- Tool calling for file read/write/edit, shell commands, search, grep, and weather
- Markdown-based Skills for reusable task guidance
- MCP stdio client adapter for external tool servers
- Permission governance for write, command, and destructive tools
- Three-layer memory: short-term context, summary memory, Milvus long-term memory
- Memory categories: `profile`, `project`, `document`, `decision`, `debug`, `conversation`
- Project RAG for source-code understanding
- Document RAG for PDF, Markdown, and text files
- Streaming CLI, chat mode, and Textual TUI
- Session copy, fork, resume, show, and Markdown export
- Run history and replay for local debugging
- LangSmith tracing plus local `doctor` / `status` diagnostics
- Optional Qwen/DashScope and OpenAI-compatible embeddings

## Architecture

```text
CLI / Chat / Textual TUI
        |
Agent Runtime (LangGraph)
        |
Tool Registry + Permission Policy
        |
Skills Context Layer
        |
MCP Adapter (optional stdio servers)
        |
Memory Layer
  - Recent session messages
  - Summary memory
  - Milvus RAG memory
        |
Indexers
  - Project source index
  - Document/PDF index
        |
Observability
  - Run history
  - Replay
  - LangSmith
  - Doctor/status
```

## Installation

```powershell
python -m pip install -e ".[dev]"
```

Install Milvus support:

```powershell
python -m pip install -e ".[dev,rag]"
```

## Configuration

Secrets belong in `.env`. Non-secret defaults belong in
`.pi-python-lite/config.json`.

```powershell
Copy-Item .env.example .env
python -m pi_python_lite config-init --overwrite --model gpt-4o-mini
python -m pi_python_lite config-show
```

Common `.env` keys:

```text
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini
OPENAI_BASE_URL=https://api.openai.com/v1

DASHSCOPE_API_KEY=...
QWEN_EMBEDDING_MODEL=text-embedding-v4
```

Do not commit `.env`, `.pi-python-lite/`, local Milvus databases, sessions, or
run records.

## Quickstart

Ask once with local streaming:

```powershell
python -m pi_python_lite ask --stream "Explain this project in three bullets."
```

Start continuous chat:

```powershell
python -m pi_python_lite chat
```

Start the full-screen TUI:

```powershell
python -m pi_python_lite tui
```

Run diagnostics:

```powershell
python -m pi_python_lite doctor
python -m pi_python_lite status
```

More walkthroughs:

- [Quickstart](examples/quickstart.md)
- [Memory and RAG](examples/memory_rag.md)
- [Document RAG](examples/document_rag.md)
- [Textual TUI](examples/tui.md)
- [Architecture](docs/architecture.md)
- [Skills](docs/skills.md)
- [Security Notes](docs/security.md)
- [GitHub Publish Guide](docs/github_publish.md)

## Agent Commands

```powershell
python -m pi_python_lite ask --stream "Read README.md and summarize it."
python -m pi_python_lite chat
python -m pi_python_lite tui
```

Useful TUI/chat slash commands:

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

## Memory And RAG

MemPilot uses three memory layers:

1. Recent JSONL session messages.
2. Summary memory stored next to the session.
3. Milvus vector memory for long-term retrieval.

Add memory:

```powershell
python -m pi_python_lite memory-add "User is building a local coding agent." `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  --memory-kind profile
```

Search memory:

```powershell
python -m pi_python_lite memory-search "What is the user building?" `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  --memory-kind profile
```

Ask with RAG:

```powershell
python -m pi_python_lite ask --stream --rag --rag-kind profile `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  "What long-term project goal is stored about me?"
```

## Project RAG

Preview project files:

```powershell
python -m pi_python_lite project-index --dry-run
```

Index source context:

```powershell
python -m pi_python_lite project-index `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

Search source context:

```powershell
python -m pi_python_lite project-search "Where is the tool permission policy implemented?" `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

Ask with project context:

```powershell
python -m pi_python_lite ask --stream --project-rag `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  "Explain the current permission system."
```

By default, project indexing includes `README.md`, `pyproject.toml`, `src/**/*.py`,
and `tests/**/*.py`, while skipping `.env`, `.pi-python-lite/`, `tmp/`, caches,
databases, and sessions.

## Document RAG

Document indexing stores chunks as `memory_kind=document`.

Supported file types:

- `.txt`
- `.md`
- `.markdown`
- `.pdf`

Markdown and plain text work without extra packages. PDF parsing is pluggable:
`mineru`, `marker`, `pypdf`, or `pdfplumber`.

Preview:

```powershell
python -m pi_python_lite doc-index docs --dry-run
```

Index documents:

```powershell
python -m pi_python_lite doc-index docs `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

Index a PDF with MinerU:

```powershell
python -m pi_python_lite doc-index D:\docs\paper.pdf --parser mineru `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

Custom parser commands can use `{input}` and `{output}` placeholders:

```powershell
$env:MINERU_COMMAND='magic-pdf -p "{input}" -o "{output}"'
$env:MARKER_COMMAND='marker_single "{input}" --output_dir "{output}"'
```

Search documents:

```powershell
python -m pi_python_lite doc-search "How does the document describe tool permissions?" `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

## Tool Governance

Dangerous tools can be governed by policy:

```powershell
python -m pi_python_lite ask "Run python --version" --tool-command-policy deny
python -m pi_python_lite tool-policy
```

Policy levels:

- `ask`: prompt before execution
- `auto`: allow automatically
- `deny`: deny automatically

Risk categories:

- write tools
- command tools
- destructive tools

Explicit allow/deny lists are also supported:

```powershell
python -m pi_python_lite ask "Create a note" --tool-allow write_file_tool
python -m pi_python_lite ask "Run a command" --tool-deny run_bash_tool
```

## Skills

Skills are Markdown files that capture reusable task guidance and inject it into
the agent context for one run.

Built-in example skills:

- `python-coding`
- `code-review`
- `rag-debug`

```powershell
python -m pi_python_lite skills-list
python -m pi_python_lite skills-show python-coding
python -m pi_python_lite skills-init api-design --description "API design workflow"
python -m pi_python_lite ask --stream --skill python-coding "Write a clean Python solution."
```

Use multiple skills with a comma-separated list:

```powershell
python -m pi_python_lite ask --stream --skill python-coding,rag-debug "Debug this RAG issue."
```

## MCP Tools

MemPilot can load tools from configured MCP stdio servers and expose them to the
same LangGraph tool-calling loop. MCP tools use the existing permission policy;
by default, configure them as `command` risk unless the server is known to be
read-only.

Example `.pi-python-lite/config.json` fragment:

```json
{
  "mcp_enabled": true,
  "mcp_servers": [
    {
      "name": "local_demo",
      "transport": "stdio",
      "command": "python",
      "args": ["path/to/mcp_server.py"],
      "danger_level": "command",
      "timeout": 30
    }
  ]
}
```

Discover MCP tools:

```powershell
python -m pi_python_lite mcp-tools
```

Ask with MCP tools:

```powershell
python -m pi_python_lite ask --stream --mcp "Use the configured MCP tool if useful."
python -m pi_python_lite chat --mcp
python -m pi_python_lite tui --mcp
```

Secrets for MCP servers should stay in environment variables or `.env`, not in
`config.json`.

## Sessions And Run History

Sessions are stored as JSONL files. Run records store execution metadata for
debugging and replay.

```powershell
python -m pi_python_lite session-list
python -m pi_python_lite session-show --limit 10
python -m pi_python_lite session-fork .pi-python-lite\sessions\default.jsonl tmp\fork.jsonl --entry-index 4
python -m pi_python_lite session-resume tmp\fork.jsonl
python -m pi_python_lite session-export --overwrite
```

Run history:

```powershell
python -m pi_python_lite run-list
python -m pi_python_lite run-show <run_id>
python -m pi_python_lite run-replay <run_id> --dry-run
```

## Observability

LangSmith tracing can be enabled through `.env` and config. Local diagnostics are
available without LangSmith:

```powershell
python -m pi_python_lite langsmith-status
python -m pi_python_lite doctor
python -m pi_python_lite status
```

## Milvus With Docker

Start Milvus standalone with Docker, then point commands at:

```text
http://localhost:19530
```

The deterministic hash embedding provider is useful for local demos and tests:

```powershell
python -m pi_python_lite memory-add "Milvus is running." `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

Use real embeddings with `--embedding-provider openai` or
`--embedding-provider qwen` after configuring credentials.

## Development

```powershell
python -m pip install -e ".[dev]"
ruff check .
pytest
python -m compileall src tests
```

GitHub Actions runs the same checks on Python 3.11 and 3.12.

## Safety Notes

MemPilot is a local prototype, not a hardened sandbox.

- Review commands before allowing command tools.
- Keep `.env` out of git.
- Keep `.pi-python-lite/`, sessions, run records, and local databases out of git.
- Use `--tool-command-policy deny` for safer demos.
- Project indexing excludes common secret/generated paths by default.

For production-grade usage, add sandboxing, stronger audit logs, checkpoint
rollback, model usage accounting, and stricter workspace isolation.

## Roadmap

- Diff preview and checkpoint rollback
- Model profiles, fallback, and token/cost tracking
- Incremental project/document indexing
- MCP Streamable HTTP transport and persistent server sessions
- Hooks lifecycle
- Docker sandbox profile
- JSON/RPC output mode

## License

MIT
