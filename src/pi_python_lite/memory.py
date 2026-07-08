"""三层记忆架构的第三层：RAG 长期记忆。

第一层短期记忆仍然由 ``JsonlSessionStore.to_langchain_messages`` 提供。
第二层摘要记忆仍然由 session 旁边的 ``.summary.md`` 文件提供。
本模块负责第三层：把历史文本切块、向量化，并写入/查询 Milvus。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from dotenv import load_dotenv

from .session import SessionEntry


DEFAULT_COLLECTION = "pi_python_lite_memory"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_RAG_LIMIT = 4
DEFAULT_HASH_DIMENSION = 64
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_OPENAI_EMBEDDING_DIMENSION = 1536
DEFAULT_QWEN_EMBEDDING_MODEL = "text-embedding-v4"
DEFAULT_QWEN_EMBEDDING_DIMENSION = 1024
DEFAULT_QWEN_EMBEDDING_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_EMBEDDING_BATCH_SIZE = 10
MAX_MILVUS_TEXT_LENGTH = 16_000
MemoryKind = Literal["profile", "project", "document", "decision", "debug", "conversation"]
DEFAULT_MEMORY_KIND: MemoryKind = "conversation"


@dataclass(frozen=True)
class MemoryDocument:
    """一段可写入向量库的记忆文本。"""

    text: str
    source: str
    memory_kind: MemoryKind = DEFAULT_MEMORY_KIND
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass(frozen=True)
class MemorySearchResult:
    """一次 RAG 检索命中的结果。"""

    text: str
    source: str
    score: float
    memory_kind: str = DEFAULT_MEMORY_KIND
    metadata: dict[str, Any] = field(default_factory=dict)


class EmbeddingProvider(Protocol):
    """向量化接口，方便测试时替换为确定性 embedding。"""

    dimension: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """把一组文本转换成向量。"""


class HashEmbeddingProvider:
    """无需外部 API 的确定性 embedding，主要用于测试和本地演示。"""

    def __init__(self, dimension: int = DEFAULT_HASH_DIMENSION):
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0 for _ in range(self.dimension)]
        tokens = text.split() or list(text)
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            vector[bucket] += 1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


class OpenAIEmbeddingProvider:
    """OpenAI-compatible embedding provider."""

    def __init__(
        self,
        model: str | None = None,
        dimension: int | None = None,
    ):
        load_dotenv()
        from langchain_openai import OpenAIEmbeddings

        selected_model = model or os.getenv("OPENAI_EMBEDDING_MODEL") or DEFAULT_OPENAI_EMBEDDING_MODEL
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL")
        selected_dimension = dimension or int(
            os.getenv("OPENAI_EMBEDDING_DIM") or DEFAULT_OPENAI_EMBEDDING_DIMENSION
        )

        kwargs: dict[str, Any] = {"model": selected_model}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url

        self._embeddings = OpenAIEmbeddings(**kwargs)
        self.dimension = selected_dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(texts)


def resolve_qwen_embedding_config(
    model: str | None = None,
    dimension: int | None = None,
) -> dict[str, Any]:
    """读取千问/DashScope embedding 配置。"""
    load_dotenv()
    selected_dimension = dimension or int(
        os.getenv("DASHSCOPE_EMBEDDING_DIM")
        or os.getenv("QWEN_EMBEDDING_DIM")
        or DEFAULT_QWEN_EMBEDDING_DIMENSION
    )
    return {
        "model": model
        or os.getenv("DASHSCOPE_EMBEDDING_MODEL")
        or os.getenv("QWEN_EMBEDDING_MODEL")
        or DEFAULT_QWEN_EMBEDDING_MODEL,
        "dimension": selected_dimension,
        "api_key": os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY"),
        "base_url": os.getenv("DASHSCOPE_BASE_URL")
        or os.getenv("QWEN_BASE_URL")
        or DEFAULT_QWEN_EMBEDDING_BASE_URL,
    }


class QwenEmbeddingProvider:
    """千问/DashScope OpenAI-compatible embedding provider."""

    def __init__(
        self,
        model: str | None = None,
        dimension: int | None = None,
    ):
        from langchain_openai import OpenAIEmbeddings

        config = resolve_qwen_embedding_config(model=model, dimension=dimension)
        self.dimension = int(config["dimension"])
        kwargs: dict[str, Any] = {
            "model": config["model"],
            "base_url": config["base_url"],
            "dimensions": self.dimension,
            "check_embedding_ctx_length": False,
            "chunk_size": DEFAULT_QWEN_EMBEDDING_BATCH_SIZE,
            "encoding_format": "float",
        }
        if config["api_key"]:
            kwargs["api_key"] = config["api_key"]

        self._embeddings = OpenAIEmbeddings(**kwargs)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(texts)


class MilvusMemoryStore:
    """Milvus 向量记忆后端。

    ``uri`` 可以是 Milvus 服务地址，例如 ``http://localhost:19530``，
    也可以是 Milvus Lite 的本地文件，例如 ``.pi-python-lite/memory.db``。
    """

    def __init__(
        self,
        uri: str | Path,
        collection_name: str = DEFAULT_COLLECTION,
        dimension: int = DEFAULT_OPENAI_EMBEDDING_DIMENSION,
        token: str | None = None,
    ):
        try:
            from pymilvus import DataType, MilvusClient
        except ImportError as exc:
            raise RuntimeError("RAG memory requires pymilvus. Install with: pip install -e .[rag]") from exc

        self.uri = str(uri)
        self.collection_name = collection_name
        self.dimension = dimension
        self._data_type = DataType
        self._client = MilvusClient(uri=self.uri, token=token)
        self._ensure_collection()

    def add_documents(
        self,
        documents: list[MemoryDocument],
        embedding_provider: EmbeddingProvider,
        *,
        dedupe: bool = True,
    ) -> int:
        """向 Milvus 写入记忆文档。"""
        if not documents:
            return 0
        candidate_rows = [
            (document, content_hash(document.text))
            for document in documents
            if document.text.strip()
        ]
        if dedupe:
            candidate_rows = [
                (document, digest)
                for document, digest in candidate_rows
                if not self._has_content_hash(digest)
            ]
        if not candidate_rows:
            return 0

        embeddings = embedding_provider.embed_texts([document.text for document, _digest in candidate_rows])
        now = time.time()
        rows = [
            {
                "id": document.id,
                "vector": vector,
                "text": document.text[:MAX_MILVUS_TEXT_LENGTH],
                "source": document.source[:1024],
                "memory_kind": document.memory_kind,
                "content_hash": digest,
                "metadata_json": json.dumps(document.metadata, ensure_ascii=False)[:8192],
                "created_at": now,
            }
            for (document, digest), vector in zip(candidate_rows, embeddings)
        ]
        self._client.insert(collection_name=self.collection_name, data=rows)
        return len(rows)

    def search(
        self,
        query: str,
        embedding_provider: EmbeddingProvider,
        limit: int = DEFAULT_RAG_LIMIT,
        memory_kind: MemoryKind | None = None,
    ) -> list[MemorySearchResult]:
        """从 Milvus 检索与 query 最相关的记忆块。"""
        if limit < 1:
            return []
        query_vector = embedding_provider.embed_texts([query])[0]
        search_kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": [query_vector],
            "limit": limit,
            "output_fields": ["text", "source", "memory_kind", "metadata_json"],
        }
        if memory_kind:
            search_kwargs["filter"] = f'memory_kind == "{memory_kind}"'
        raw_results = self._client.search(**search_kwargs)
        hits = raw_results[0] if raw_results else []
        results: list[MemorySearchResult] = []
        for hit in hits:
            entity = hit.get("entity", hit)
            metadata_json = entity.get("metadata_json") or "{}"
            try:
                metadata = json.loads(metadata_json)
            except json.JSONDecodeError:
                metadata = {}
            score = float(hit.get("distance", hit.get("score", 0.0)))
            results.append(
                MemorySearchResult(
                    text=entity.get("text", ""),
                    source=entity.get("source", ""),
                    score=score,
                    memory_kind=entity.get("memory_kind", DEFAULT_MEMORY_KIND),
                    metadata=metadata,
                )
            )
        return results

    def _has_content_hash(self, digest: str) -> bool:
        try:
            result = self._client.query(
                collection_name=self.collection_name,
                filter=f'content_hash == "{digest}"',
                output_fields=["id"],
                limit=1,
            )
        except Exception:
            return False
        return bool(result)

    def _ensure_collection(self) -> None:
        if self._client.has_collection(self.collection_name):
            self._client.load_collection(self.collection_name)
            return

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("id", self._data_type.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("vector", self._data_type.FLOAT_VECTOR, dim=self.dimension)
        schema.add_field("text", self._data_type.VARCHAR, max_length=MAX_MILVUS_TEXT_LENGTH)
        schema.add_field("source", self._data_type.VARCHAR, max_length=1024)
        schema.add_field("memory_kind", self._data_type.VARCHAR, max_length=32)
        schema.add_field("content_hash", self._data_type.VARCHAR, max_length=64)
        schema.add_field("metadata_json", self._data_type.VARCHAR, max_length=8192)
        schema.add_field("created_at", self._data_type.DOUBLE)

        index_params = self._client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        self._client.load_collection(self.collection_name)


def create_embedding_provider(name: str = "openai", dimension: int | None = None) -> EmbeddingProvider:
    """根据名称创建 embedding provider。"""
    normalized = name.lower().strip()
    if normalized == "hash":
        return HashEmbeddingProvider(dimension=dimension or DEFAULT_HASH_DIMENSION)
    if normalized == "openai":
        return OpenAIEmbeddingProvider(dimension=dimension)
    if normalized in {"qwen", "dashscope", "tongyi"}:
        return QwenEmbeddingProvider(dimension=dimension)
    raise ValueError("embedding provider must be 'openai', 'qwen', 'dashscope', 'tongyi', or 'hash'")


def normalize_memory_kind(value: str) -> MemoryKind:
    """校验并规范化记忆分类。"""
    normalized = value.strip().lower()
    allowed = {"profile", "project", "document", "decision", "debug", "conversation"}
    if normalized not in allowed:
        raise ValueError("memory kind must be profile, project, document, decision, debug, or conversation")
    return normalized  # type: ignore[return-value]


def normalize_text_for_hash(text: str) -> str:
    """归一化文本，供硬去重使用。"""
    return " ".join(text.strip().split())


def content_hash(text: str) -> str:
    """计算记忆内容哈希。"""
    return hashlib.sha256(normalize_text_for_hash(text).encode("utf-8")).hexdigest()


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """把长文本切成带重叠窗口的小块。"""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    normalized = text.strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        chunks.append(normalized[start:end].strip())
        if end == len(normalized):
            break
        start = end - overlap
    return [chunk for chunk in chunks if chunk]


def build_memory_documents(
    text: str,
    source: str,
    metadata: dict[str, Any] | None = None,
    memory_kind: MemoryKind = DEFAULT_MEMORY_KIND,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[MemoryDocument]:
    """把一段文本切块并转换成 MemoryDocument。"""
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    base_metadata = metadata or {}
    return [
        MemoryDocument(
            text=chunk,
            source=source,
            memory_kind=memory_kind,
            metadata={**base_metadata, "chunk_index": index, "chunk_count": len(chunks)},
        )
        for index, chunk in enumerate(chunks)
    ]


def session_entries_to_text(entries: list[SessionEntry], include_tools: bool = False) -> str:
    """把历史 session 记录转换成适合写入 RAG 的文本。"""
    allowed_roles = {"system", "user", "assistant"}
    if include_tools:
        allowed_roles.add("tool")

    lines = []
    for entry in entries:
        if entry.role not in allowed_roles:
            continue
        content = entry.content.strip()
        if not content:
            continue
        lines.append(f"[{entry.role}] {content}")
    return "\n\n".join(lines)


def build_session_memory_documents(
    entries: list[SessionEntry],
    source: str,
    include_tools: bool = False,
    memory_kind: MemoryKind = DEFAULT_MEMORY_KIND,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[MemoryDocument]:
    """把一个 JSONL session 转换成可索引的 RAG 文档块。"""
    text = session_entries_to_text(entries, include_tools=include_tools)
    return build_memory_documents(
        text,
        source=source,
        metadata={"kind": "session", "memory_kind": memory_kind, "include_tools": include_tools},
        memory_kind=memory_kind,
        chunk_size=chunk_size,
        overlap=overlap,
    )


def build_turn_memory_documents(
    *,
    prompt: str,
    answer: str,
    source: str,
    tool_calls: list[dict[str, Any]] | None = None,
    include_tools: bool = False,
    memory_kind: MemoryKind = DEFAULT_MEMORY_KIND,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[MemoryDocument]:
    """把一次 ask 运行结果转换成可索引的 RAG 文档块。"""
    lines = [
        f"[user] {prompt.strip()}",
        f"[assistant] {answer.strip()}",
    ]
    if include_tools:
        for tool_call in tool_calls or []:
            tool_name = tool_call.get("tool_name", "unknown_tool")
            args = json.dumps(tool_call.get("args", {}), ensure_ascii=False)
            permission = tool_call.get("permission")
            lines.append(f"[tool] {tool_name} args={args} permission={permission}")

    text = "\n\n".join(line for line in lines if line.strip())
    return build_memory_documents(
        text,
        source=source,
        memory_kind=memory_kind,
        metadata={
            "kind": "turn",
            "memory_kind": memory_kind,
            "include_tools": include_tools,
            "tool_call_count": len(tool_calls or []),
        },
        chunk_size=chunk_size,
        overlap=overlap,
    )


def format_rag_context(results: list[MemorySearchResult]) -> str:
    """把 RAG 命中结果整理成系统提示词可读的文本。"""
    if not results:
        return ""
    sections = []
    for index, result in enumerate(results, start=1):
        sections.append(
            "\n".join(
                [
                    f"[记忆 {index}] kind={result.memory_kind} source={result.source} score={result.score:.4f}",
                    result.text,
                ]
            )
        )
    return "\n\n".join(sections)
