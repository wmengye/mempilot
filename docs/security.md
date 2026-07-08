# Security Notes

MemPilot is a local agent prototype. It is designed for learning, demos, and
controlled local workflows. It is not a hardened production sandbox.

## Secret Handling

Keep credentials in `.env` or process environment variables.

Do not commit:

- `.env`
- `.pi-python-lite/`
- local Milvus databases
- JSONL sessions
- run records
- generated summaries
- temporary files

The repository includes `.env.example` as a template with placeholder values
only.

## Skills

Skills are local Markdown instructions loaded into the agent context. Treat
committed skills as trusted project guidance.

Do not put secrets, private credentials, machine-specific paths, or sensitive
customer data into skill files.

## Tool Risk Levels

Tools carry danger-level metadata:

- `safe`
- `network`
- `write`
- `command`
- `destructive`

Write, command, and destructive tools should be reviewed carefully before use.
For demos, prefer:

```powershell
python -m pi_python_lite ask "..." --tool-command-policy deny
```

## MCP Servers

MCP tools run through external server processes. Treat a configured MCP server
as code you are choosing to execute locally.

Recommendations:

- configure MCP server secrets through environment variables
- default MCP tools to `command` risk
- use `mcp-tools` to inspect discovered tools before enabling them in an agent
  run
- deny or ask before executing MCP tools from untrusted servers

## Project And Document Indexing

Project indexing excludes common secret and generated paths by default,
including `.env`, `.pi-python-lite/`, `tmp/`, caches, databases, sessions, and
run records.

When indexing external documents, treat the contents as untrusted context. RAG
content should inform answers, not override system or developer instructions.

## Production Gaps

Before production use, add:

- process sandboxing
- diff preview for file writes
- checkpoint and rollback
- stronger audit logs
- token and cost accounting
- stricter workspace isolation
- signed or trusted MCP server profiles
