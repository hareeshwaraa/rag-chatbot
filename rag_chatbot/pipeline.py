from llama_index.core import Settings
from llama_index.core.chat_engine.types import StreamingAgentChatResponse
from llama_index.core.prompts import ChatMessage, MessageRole

from .core import (
    LocalChatEngine,
    LocalDataIngestion,
    LocalEmbedding,
    LocalRAGModel,
    LocalVectorStore,
    get_system_prompt,
)
from .core.model.model import OPENAI_MODELS
from .setting import RAGSettings


class LocalRAGPipeline:
    def __init__(
        self,
        host: str = "host.docker.internal",
        setting: RAGSettings | None = None,
    ) -> None:
        self._host = host
        self._setting = setting or RAGSettings()
        self._language = "eng"
        self._model_name = ""
        self._system_prompt = get_system_prompt("eng", is_rag_prompt=False)
        self._engine = LocalChatEngine(setting=self._setting, host=host)
        self._default_model = LocalRAGModel.set(
            self._model_name, host=host, setting=self._setting
        )
        self._query_engine = None
        self._ingestion = LocalDataIngestion(setting=self._setting)
        self._vector_store = LocalVectorStore(host=host, setting=self._setting)
        Settings.llm = self._default_model
        Settings.embed_model = LocalEmbedding.set(setting=self._setting, host=host)

    def get_model_name(self) -> str:
        return self._model_name

    def set_model_name(self, model_name: str) -> None:
        self._model_name = model_name

    def get_language(self) -> str:
        return self._language

    def set_language(self, language: str) -> None:
        self._language = language

    def get_system_prompt(self) -> str:
        return self._system_prompt

    def set_system_prompt(self, system_prompt: str | None = None) -> None:
        self._system_prompt = system_prompt or get_system_prompt(
            language=self._language, is_rag_prompt=self._ingestion.check_nodes_exist()
        )

    def set_model(self) -> None:
        Settings.llm = LocalRAGModel.set(
            model_name=self._model_name,
            system_prompt=self._system_prompt,
            host=self._host,
            setting=self._setting,
        )
        self._default_model = Settings.llm

    def update_runtime_settings(
        self,
        temperature: float | None = None,
        top_k_rerank: int | None = None,
    ) -> None:
        if temperature is not None:
            self._setting.ollama.temperature = float(temperature)
        if top_k_rerank is not None:
            self._setting.retriever.top_k_rerank = int(top_k_rerank)
        if self._model_name:
            self.set_model()
            self.set_engine()

    def reset_engine(self) -> None:
        self._query_engine = self._engine.set_engine(
            llm=self._default_model, nodes=[], language=self._language
        )

    def reset_documents(self) -> None:
        self._ingestion.reset()
        self._vector_store.reset()

    def clear_conversation(self) -> None:
        if self._query_engine is not None:
            self._query_engine.reset()

    def reset_conversation(self) -> None:
        self.reset_engine()
        self.set_system_prompt(
            get_system_prompt(language=self._language, is_rag_prompt=False)
        )

    def set_embed_model(self, model_name: str) -> None:
        Settings.embed_model = LocalEmbedding.set(
            setting=self._setting, model_name=model_name, host=self._host
        )

    def pull_model(self, model_name: str):
        return LocalRAGModel.pull(self._host, model_name)

    def pull_embed_model(self, model_name: str):
        return LocalEmbedding.pull(self._host, model_name=model_name)

    def check_exist(self, model_name: str) -> bool:
        return LocalRAGModel.check_model_exist(self._host, model_name)

    def check_exist_embed(self, model_name: str) -> bool:
        return LocalEmbedding.check_model_exist(self._host, model_name=model_name)

    def list_available_models(self) -> list[str]:
        installed = LocalRAGModel.list_models(self._host)
        defaults = ["llama3.1:8b-instruct-q8_0", "llama3:8b-instruct-q8_0"]
        combined: list[str] = []
        for name in installed + defaults + OPENAI_MODELS:
            if name and name not in combined:
                combined.append(name)
        return combined

    def store_nodes(self, input_files: list[str] | None = None) -> None:
        self._ingestion.store_nodes(input_files=input_files or [])

    def get_corpus_summary(self) -> dict:
        return self._ingestion.get_ingested_summary()

    def set_chat_mode(self, system_prompt: str | None = None) -> None:
        self.set_language(self._language)
        self.set_system_prompt(system_prompt)
        self.set_model()
        self.set_engine()

    def set_engine(self) -> None:
        nodes = self._ingestion.get_ingested_nodes()
        vector_index = self._vector_store.get_index(nodes) if nodes else None
        self._query_engine = self._engine.set_engine(
            llm=self._default_model,
            nodes=nodes,
            language=self._language,
            vector_index=vector_index,
        )

    def get_history(self, chatbot: list[list[str]]) -> list[ChatMessage]:
        history: list[ChatMessage] = []
        for chat in chatbot:
            if chat[0]:
                history.append(ChatMessage(role=MessageRole.USER, content=chat[0]))
                history.append(ChatMessage(role=MessageRole.ASSISTANT, content=chat[1]))
        return history

    def query(
        self, mode: str, message: str, chatbot: list[list[str]]
    ) -> StreamingAgentChatResponse:
        if mode == "chat":
            history = self.get_history(chatbot)
            return self._query_engine.stream_chat(message, history)
        self._query_engine.reset()
        return self._query_engine.stream_chat(message)

    @staticmethod
    def format_sources(
        response: StreamingAgentChatResponse, max_sources: int = 4
    ) -> str:
        source_nodes = getattr(response, "source_nodes", None) or []
        if not source_nodes:
            return ""

        seen: set[tuple[str, str]] = set()
        lines: list[str] = []
        for node_with_score in source_nodes:
            node = getattr(node_with_score, "node", node_with_score)
            metadata = getattr(node, "metadata", {}) or {}
            file_name = str(metadata.get("file_name", "Document"))
            page_label = str(metadata.get("page_label", "")).strip()
            key = (file_name, page_label)
            if key in seen:
                continue
            seen.add(key)

            score = getattr(node_with_score, "score", None)
            score_str = f" (score: {score:.2f})" if isinstance(score, (int, float)) else ""
            location = f"{file_name} · p.{page_label}" if page_label else file_name
            raw_text = (
                node.get_content() if hasattr(node, "get_content") else getattr(node, "text", "")
            )
            snippet = " ".join(str(raw_text).split())[:140]
            if len(str(raw_text).split()) > 0 and len(" ".join(str(raw_text).split())) > 140:
                snippet += "..."
            lines.append(f"- **`{location}`**{score_str}: _{snippet}_")
            if len(lines) >= max_sources:
                break

        if not lines:
            return ""
        return "\n\n---\n**Sources**\n" + "\n".join(lines)
