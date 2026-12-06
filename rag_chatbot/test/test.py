from types import SimpleNamespace

from llama_index.core.chat_engine import SimpleChatEngine
from llama_index.core.llms.mock import MockLLM

from rag_chatbot.core.engine import LocalChatEngine
from rag_chatbot.core.ingestion import LocalDataIngestion
from rag_chatbot.core.prompt import (
    get_context_prompt,
    get_query_gen_prompt,
    get_single_select_prompt,
    get_system_prompt,
)
from rag_chatbot.pipeline import LocalRAGPipeline
from rag_chatbot.setting import RAGSettings


def test_rag_settings_defaults():
    settings = RAGSettings()
    assert settings.ollama.port == 11434
    assert settings.retriever.top_k_rerank == 6
    assert settings.ingestion.chunk_size == 512
    assert settings.storage.collection_name == "collection"


def test_ingestion_text_md_csv_and_summary(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("LlamaIndex builds RAG pipelines locally.", encoding="utf-8")

    md_file = tmp_path / "guide.md"
    md_file.write_text("# Setup\nRun Ollama on port 11434.", encoding="utf-8")

    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("model,score\nllama3,0.92\n", encoding="utf-8")

    ingestion = LocalDataIngestion()
    nodes = ingestion.store_nodes(
        [str(txt_file), str(md_file), str(csv_file)],
        embed_nodes=False,
    )

    assert len(nodes) >= 3
    assert ingestion.check_nodes_exist() is True

    summary = ingestion.get_ingested_summary()
    assert summary["file_count"] == 3
    assert summary["files"] == ["notes.txt", "guide.md", "metrics.csv"]
    assert summary["chunk_count"] == len(nodes)

    ingestion.reset()
    assert ingestion.check_nodes_exist() is False
    assert ingestion.get_ingested_summary()["file_count"] == 0


def test_ingestion_filter_preserves_vietnamese_and_punctuation():
    ingestion = LocalDataIngestion()
    cleaned = ingestion._filter_text("Xin   chào!   RAG   2026...   ")
    assert cleaned == "Xin chào! RAG 2026..."


def test_format_sources_deduplicates_and_formats():
    node_a1 = SimpleNamespace(
        node=SimpleNamespace(
            metadata={"file_name": "report.pdf", "page_label": "3"},
            get_content=lambda: "Hybrid BM25 and vector search improves recall.",
        ),
        score=0.9123,
    )
    node_a1_dup = SimpleNamespace(
        node=SimpleNamespace(
            metadata={"file_name": "report.pdf", "page_label": "3"},
            get_content=lambda: "Duplicate page chunk should be skipped.",
        ),
        score=0.88,
    )
    node_b = SimpleNamespace(
        node=SimpleNamespace(
            metadata={"file_name": "notes.md"},
            get_content=lambda: "ChromaDB persists embeddings across sessions.",
        ),
        score=0.845,
    )

    fake_response = SimpleNamespace(source_nodes=[node_a1, node_a1_dup, node_b])
    formatted = LocalRAGPipeline.format_sources(fake_response)

    assert "**Sources**" in formatted
    assert "`report.pdf · p.3`" in formatted
    assert "(score: 0.91)" in formatted
    assert "`notes.md`" in formatted
    assert "Duplicate page chunk" not in formatted


def test_chat_engine_falls_back_to_simple_when_no_nodes():
    engine = LocalChatEngine(host="localhost")
    chat_engine = engine.set_engine(llm=MockLLM(), nodes=[], language="eng")
    assert isinstance(chat_engine, SimpleChatEngine)


def test_prompt_helpers_return_bilingual_templates():
    assert "helpful" in get_system_prompt("eng", is_rag_prompt=True)
    assert "trợ lí" in get_system_prompt("vi", is_rag_prompt=True)
    assert "{context_str}" in get_context_prompt("eng")
    assert "{num_queries}" in get_query_gen_prompt("eng").template
    assert "{query_str}" in get_single_select_prompt("vi")
