import os
import chromadb
from dotenv import load_dotenv
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import BaseNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from ...setting import RAGSettings

load_dotenv()


class LocalVectorStore:
    """Manages persistent ChromaDB-backed vector indices for ingested nodes."""

    def __init__(
        self,
        host: str = "host.docker.internal",
        setting: RAGSettings | None = None,
    ) -> None:
        self._host = host
        self._setting = setting or RAGSettings()
        self._client = self._create_client()

    def _create_client(self):
        if self._host == "host.docker.internal":
            try:
                client = chromadb.HttpClient(
                    host="chromadb",
                    port=self._setting.storage.port,
                )
                client.heartbeat()
                return client
            except Exception:
                pass

        persist_dir = self._setting.storage.persist_dir_chroma
        os.makedirs(persist_dir, exist_ok=True)
        return chromadb.PersistentClient(path=persist_dir)

    def _get_chroma_store(self) -> ChromaVectorStore:
        collection = self._client.get_or_create_collection(
            name=self._setting.storage.collection_name
        )
        return ChromaVectorStore(chroma_collection=collection)

    def get_index(self, nodes: list[BaseNode]) -> VectorStoreIndex | None:
        if len(nodes) == 0:
            return None
        vector_store = self._get_chroma_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex(nodes=nodes, storage_context=storage_context)

    def load_index(self) -> VectorStoreIndex | None:
        collection = self._client.get_or_create_collection(
            name=self._setting.storage.collection_name
        )
        if collection.count() == 0:
            return None
        vector_store = ChromaVectorStore(chroma_collection=collection)
        return VectorStoreIndex.from_vector_store(vector_store=vector_store)

    def reset(self) -> None:
        try:
            self._client.delete_collection(name=self._setting.storage.collection_name)
        except Exception:
            pass
