import os
import torch
import requests
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from transformers import AutoModel, AutoTokenizer
from ...setting import RAGSettings
from dotenv import load_dotenv


load_dotenv()


class LocalEmbedding:
    @staticmethod
    def set(
        setting: RAGSettings | None = None,
        model_name: str | None = None,
        **kwargs,
    ):
        setting = setting or RAGSettings()
        target_model = model_name or setting.ingestion.embed_llm
        if target_model != "text-embedding-ada-002":
            return HuggingFaceEmbedding(
                model=AutoModel.from_pretrained(
                    target_model, torch_dtype=torch.float16, trust_remote_code=True
                ),
                tokenizer=AutoTokenizer.from_pretrained(
                    target_model, torch_dtype=torch.float16
                ),
                cache_folder=os.path.join(os.getcwd(), setting.ingestion.cache_folder),
                trust_remote_code=True,
                embed_batch_size=setting.ingestion.embed_batch_size,
            )
        return OpenAIEmbedding()

    @staticmethod
    def pull(host: str, **kwargs):
        setting = RAGSettings()
        payload = {"name": setting.ingestion.embed_llm}
        return requests.post(
            f"http://{host}:{setting.ollama.port}/api/pull", json=payload, stream=True
        )

    @staticmethod
    def check_model_exist(host: str, **kwargs) -> bool:
        setting = RAGSettings()
        try:
            data = requests.get(
                f"http://{host}:{setting.ollama.port}/api/tags", timeout=2.0
            ).json()
        except Exception:
            return False
        models = data.get("models") or []
        list_model = [d["name"] for d in models if "name" in d]
        return setting.ingestion.embed_llm in list_model
