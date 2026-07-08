# Architecture

MemPilot is organized around a small local agent runtime with explicit
boundaries between model execution, tool governance, memory, indexing, and
observability.

```mermaid
flowchart TD
    UI["CLI / Chat / Textual TUI"] --> Agent["LangGraph Agent Runtime"]
    Agent --> Tools["Tool Registry"]
    Agent --> Policy["Permission Policy"]
    Agent --> Skills["Skills Context Layer"]
    Tools --> Builtins["Built-in Tools"]
    Tools --> MCP["MCP stdio Adapter"]
    Agent --> Memory["Memory Context Builder"]
    Memory --> Session["Short-term JSONL Session"]
    Memory --> Summary["Summary Memory"]
    Memory --> RAG["Milvus Vector Memory"]
    Indexers["Project / Document Indexers"] --> RAG
    Agent --> History["Run History / Replay"]
    Agent --> Trace["LangSmith Tracing"]
    Doctor["doctor / status"] --> Tools
    Doctor --> Memory
    Doctor --> Trace
```

## Agent Runtime

The runtime is implemented with LangGraph and LangChain-compatible tools. The
agent receives:

- the system prompt
- optional summary memory
- optional RAG memory
- recent session messages
- the current user prompt

The same runtime supports normal output and local streaming output. Streaming
emits token, tool-call, tool-result, and final events so CLI/chat/TUI can share
one execution contract.

## Tool System

Tools are described by `ToolDefinition`, which carries:

- tool name
- description
- Pydantic input schema
- execution function
- category
- danger level
- network metadata

Built-in tools and MCP tools are converted into the same structure. This keeps
tool execution, permission checks, tracing, and run history consistent.

## Skills

Skills are Markdown files that capture reusable task guidance. Selected skills
are loaded from the configured skills directory and injected as system context
for the current run.

This keeps repeated workflows, coding conventions, review checklists, and RAG
debugging procedures out of one large global prompt while still making them
available when needed.

## Permission Governance

Dangerous tools are controlled by policy:

- `ask`: ask before execution
- `auto`: allow automatically
- `deny`: deny automatically

Policy can be set globally, by danger level, or through explicit allow/deny
tool lists. MCP tools default to `command` risk because external servers may
touch local files, shell commands, browser state, or network resources.

## Memory

MemPilot uses three layers of memory:

1. Short-term session window from JSONL session files.
2. Summary memory stored beside each session.
3. Milvus vector memory for long-term retrieval.

Long-term memory supports categories such as `profile`, `project`, `document`,
`decision`, `debug`, and `conversation`.

## RAG Indexers

Project indexing discovers source files with safe include/exclude defaults.
Document indexing supports text, Markdown, and optional PDF backends. Both
produce memory documents that are chunked, embedded, deduplicated, and stored in
Milvus.

## Observability

Run history stores local JSON records for each `ask` execution. Replay can reuse
the recorded prompt and major options. LangSmith integration is optional and
uses environment variables for secrets.
