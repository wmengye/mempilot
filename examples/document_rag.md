# Document RAG

Document indexing stores PDF, Markdown, and text files as
`memory_kind=document`.

Supported file types:

- `.txt`
- `.md`
- `.markdown`
- `.pdf`

PDF parsing is pluggable. Use `--parser mineru` or `--parser marker` when those
tools are installed, or use `pypdf` / `pdfplumber` after installing the matching
Python package.

## Preview Documents

```powershell
python -m pi_python_lite doc-index docs --dry-run
python -m pi_python_lite doc-index README.md --dry-run
```

## Index Documents

```powershell
python -m pi_python_lite doc-index docs `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

Use MinerU:

```powershell
python -m pi_python_lite doc-index D:\docs\paper.pdf --parser mineru `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

Use a custom parser command:

```powershell
$env:MINERU_COMMAND='magic-pdf -p "{input}" -o "{output}"'
$env:MARKER_COMMAND='marker_single "{input}" --output_dir "{output}"'
```

## Search Documents

```powershell
python -m pi_python_lite doc-search "How does the document describe tool permissions?" `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64
```

## Ask With Document RAG

```powershell
python -m pi_python_lite ask --stream --rag --rag-kind document `
  --memory-uri http://localhost:19530 `
  --embedding-provider hash `
  --embedding-dim 64 `
  "Answer from indexed documents: how are tool permissions designed?"
```
