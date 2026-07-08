"""三层记忆架构的 RAG 辅助逻辑测试。"""

from pi_python_lite.memory import (
    HashEmbeddingProvider,
    MemorySearchResult,
    build_memory_documents,
    build_session_memory_documents,
    build_turn_memory_documents,
    chunk_text,
    content_hash,
    format_rag_context,
    normalize_memory_kind,
    normalize_text_for_hash,
    resolve_qwen_embedding_config,
    session_entries_to_text,
)
from pi_python_lite.session import JsonlSessionStore


def test_chunk_text_uses_overlap() -> None:
    chunks = chunk_text("abcdefghij", chunk_size=4, overlap=1)

    assert chunks == ["abcd", "defg", "ghij"]


def test_hash_embedding_provider_is_deterministic_and_normalized() -> None:
    provider = HashEmbeddingProvider(dimension=8)

    first = provider.embed_texts(["hello world"])[0]
    second = provider.embed_texts(["hello world"])[0]

    assert first == second
    assert len(first) == 8
    assert round(sum(value * value for value in first), 6) == 1.0


def test_build_memory_documents_adds_chunk_metadata() -> None:
    documents = build_memory_documents("abcdefghij", source="manual", memory_kind="project", chunk_size=4, overlap=1)

    assert [document.text for document in documents] == ["abcd", "defg", "ghij"]
    assert documents[0].source == "manual"
    assert documents[0].memory_kind == "project"
    assert documents[0].metadata == {"chunk_index": 0, "chunk_count": 3}


def test_session_entries_to_text_excludes_tools_by_default(tmp_path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("user", "question")
    store.append("tool", "tool output")
    store.append("assistant", "answer")

    text = session_entries_to_text(store.read_entries())

    assert "[user] question" in text
    assert "[assistant] answer" in text
    assert "tool output" not in text


def test_build_session_memory_documents_can_include_tools(tmp_path) -> None:
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    store.append("user", "question")
    store.append("tool", "tool output")

    documents = build_session_memory_documents(
        store.read_entries(),
        source="session.jsonl",
        include_tools=True,
        chunk_size=200,
    )

    assert len(documents) == 1
    assert "[tool] tool output" in documents[0].text
    assert documents[0].metadata["kind"] == "session"
    assert documents[0].metadata["memory_kind"] == "conversation"
    assert documents[0].metadata["include_tools"] is True


def test_format_rag_context_includes_source_and_score() -> None:
    context = format_rag_context(
        [
            MemorySearchResult(
                text="用户喜欢 LangGraph。",
                source="session.jsonl",
                score=0.87,
            )
        ]
    )

    assert "[记忆 1] kind=conversation source=session.jsonl score=0.8700" in context
    assert "用户喜欢 LangGraph。" in context


def test_build_turn_memory_documents_indexes_one_ask_turn() -> None:
    documents = build_turn_memory_documents(
        prompt="我的项目目标是什么？",
        answer="你的目标是做 Python agent。",
        source="session.jsonl",
        tool_calls=[
            {
                "tool_name": "read_file_tool",
                "args": {"path": "README.md"},
                "permission": None,
            }
        ],
        include_tools=True,
        memory_kind="decision",
        chunk_size=500,
    )

    assert len(documents) == 1
    assert "[user] 我的项目目标是什么？" in documents[0].text
    assert "[assistant] 你的目标是做 Python agent。" in documents[0].text
    assert "[tool] read_file_tool" in documents[0].text
    assert documents[0].memory_kind == "decision"
    assert documents[0].metadata["kind"] == "turn"
    assert documents[0].metadata["memory_kind"] == "decision"
    assert documents[0].metadata["include_tools"] is True
    assert documents[0].metadata["tool_call_count"] == 1


def test_build_turn_memory_documents_excludes_tools_by_default() -> None:
    documents = build_turn_memory_documents(
        prompt="问题",
        answer="回答",
        source="session.jsonl",
        tool_calls=[{"tool_name": "run_bash_tool"}],
        chunk_size=500,
    )

    assert "[tool]" not in documents[0].text
    assert documents[0].metadata["include_tools"] is False
    assert documents[0].metadata["tool_call_count"] == 1


def test_memory_kind_validation_and_content_hash_normalization() -> None:
    assert normalize_memory_kind(" Project ") == "project"
    assert normalize_memory_kind(" Document ") == "document"
    assert normalize_text_for_hash(" hello \n world ") == "hello world"
    assert content_hash("hello   world") == content_hash("hello world")


def test_resolve_qwen_embedding_config_reads_dashscope_env(monkeypatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4")
    monkeypatch.setenv("DASHSCOPE_EMBEDDING_DIM", "2048")

    config = resolve_qwen_embedding_config()

    assert config == {
        "model": "text-embedding-v4",
        "dimension": 2048,
        "api_key": "test-key",
        "base_url": "https://example.test/v1",
    }


def test_qwen_embedding_provider_disables_tokenized_inputs(monkeypatch) -> None:
    captured_kwargs = {}

    class FakeOpenAIEmbeddings:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setitem(
        __import__("sys").modules,
        "langchain_openai",
        type("FakeModule", (), {"OpenAIEmbeddings": FakeOpenAIEmbeddings}),
    )

    from pi_python_lite.memory import QwenEmbeddingProvider

    provider = QwenEmbeddingProvider(dimension=1024)

    assert provider.dimension == 1024
    assert captured_kwargs["check_embedding_ctx_length"] is False
    assert captured_kwargs["chunk_size"] == 10
    assert captured_kwargs["encoding_format"] == "float"
