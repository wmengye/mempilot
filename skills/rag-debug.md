---
name: rag-debug
description: Diagnose retrieval, chunking, embedding, and memory issues.
tags: [rag, memory, debugging]
---

# Purpose

Use this skill when the user is debugging RAG, Milvus, embeddings, project
indexing, document indexing, or memory recall quality.

# Instructions

- Separate indexing problems from retrieval problems.
- Check collection name, URI, embedding provider, and vector dimension first.
- Confirm whether the expected memory kind is being searched.
- Prefer deterministic hash embeddings for local smoke tests.
- Suggest small probe commands before changing larger architecture.
