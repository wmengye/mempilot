# Memory And RAG

MemPilot has three memory layers:

1. Recent session messages.
2. Summary memory for older conversation history.
3. Milvus-backed vector memory.

## Start Milvus

Use an existing Milvus instance or start Milvus standalone with Docker. The
examples below assume:

```text
http://localhost:19530
```

## Add Long-Term Memory

```powershell
python -m pi_python_lite memory-add "User is building a local coding agent with LangGraph and Milvus." `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  --memory-kind profile
```

## Search Memory

```powershell
python -m pi_python_lite memory-search "What is the user building?" `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  --memory-kind profile
```

## Ask With RAG

```powershell
python -m pi_python_lite ask --stream --rag --rag-kind profile `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  "What long-term project goal is stored about me?"
```

## Auto-Index Completed Turns

```powershell
python -m pi_python_lite ask --stream --rag-auto-index --rag-index-kind conversation `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  "Remember that I prefer small, testable agent features."
```
