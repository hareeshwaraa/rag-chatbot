import os
import re
from typing import Any, List

import fitz
import pandas as pd
from dotenv import load_dotenv
from llama_index.core import Document, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from tqdm import tqdm

from ...setting import RAGSettings

load_dotenv()


class LocalDataIngestion:
    """Format-aware document loader and chunking pipeline for PDF, TXT, MD, and CSV."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}

    def __init__(self, setting: RAGSettings | None = None) -> None:
        self._setting = setting or RAGSettings()
        self._node_store: dict[str, List[BaseNode]] = {}
        self._ingested_file: list[str] = []

    def _filter_text(self, text: str) -> str:
        # Preserve ASCII, Vietnamese Unicode characters, and standard punctuation.
        pattern = r'[a-zA-Z0-9 \u00C0-\u01B0\u1EA0-\u1EF9`~!@#$%^&*()_\-+=\[\]{}|\\;:\'",.<>/?]+'
        matches = re.findall(pattern, text)
        filtered_text = " ".join(matches)
        return re.sub(r"\s+", " ", filtered_text.strip())

    def _load_documents(self, input_file: str, file_name: str) -> list[Document]:
        ext = os.path.splitext(file_name)[1].lower()
        if ext == ".pdf":
            return self._load_pdf(input_file, file_name)
        if ext == ".csv":
            return self._load_csv(input_file, file_name)
        if ext in {".txt", ".md"}:
            return self._load_text(input_file, file_name, ext.lstrip("."))
        # Fallback to PyMuPDF for any other supported document format
        return self._load_pdf(input_file, file_name)

    def _load_pdf(self, input_file: str, file_name: str) -> list[Document]:
        documents: list[Document] = []
        with fitz.open(input_file) as pdf:
            for page_idx, page in enumerate(pdf):
                page_text = self._filter_text(page.get_text("text"))
                if not page_text:
                    continue
                documents.append(
                    Document(
                        text=page_text,
                        metadata={
                            "file_name": file_name,
                            "page_label": str(page_idx + 1),
                            "file_type": "pdf",
                        },
                    )
                )
        return documents

    def _load_text(
        self, input_file: str, file_name: str, file_type: str
    ) -> list[Document]:
        with open(input_file, "r", encoding="utf-8", errors="replace") as f:
            raw_text = f.read()
        cleaned = self._filter_text(raw_text)
        if not cleaned:
            return []
        return [
            Document(
                text=cleaned,
                metadata={
                    "file_name": file_name,
                    "file_type": file_type,
                },
            )
        ]

    def _load_csv(self, input_file: str, file_name: str) -> list[Document]:
        df = pd.read_csv(input_file)
        if df.empty:
            return []
        rows: list[str] = []
        for idx, row in df.iterrows():
            pairs = [
                f"{col}: {val}"
                for col, val in row.items()
                if pd.notna(val) and str(val).strip() != ""
            ]
            if pairs:
                rows.append(f"Row {idx + 1} | " + " | ".join(pairs))
        text = self._filter_text("\n".join(rows))
        if not text:
            return []
        return [
            Document(
                text=text,
                metadata={
                    "file_name": file_name,
                    "file_type": "csv",
                },
            )
        ]

    def store_nodes(
        self,
        input_files: list[str],
        embed_nodes: bool = True,
        embed_model: Any | None = None,
    ) -> List[BaseNode]:
        return_nodes: List[BaseNode] = []
        self._ingested_file = []
        if len(input_files) == 0:
            return return_nodes

        splitter = SentenceSplitter.from_defaults(
            chunk_size=self._setting.ingestion.chunk_size,
            chunk_overlap=self._setting.ingestion.chunk_overlap,
            paragraph_separator=self._setting.ingestion.paragraph_sep,
            secondary_chunking_regex=self._setting.ingestion.chunking_regex,
        )
        if embed_nodes:
            Settings.embed_model = embed_model or Settings.embed_model

        for input_file in tqdm(input_files, desc="Ingesting data"):
            file_name = os.path.basename(input_file.strip())
            if file_name not in self._ingested_file:
                self._ingested_file.append(file_name)

            if file_name in self._node_store:
                return_nodes.extend(self._node_store[file_name])
                continue

            docs = self._load_documents(input_file.strip(), file_name)
            if not docs:
                self._node_store[file_name] = []
                continue

            nodes = splitter(docs, show_progress=True)
            if embed_nodes and nodes:
                nodes = Settings.embed_model(nodes, show_progress=True)
            self._node_store[file_name] = nodes
            return_nodes.extend(nodes)

        return return_nodes

    def reset(self) -> None:
        self._node_store = {}
        self._ingested_file = []

    def check_nodes_exist(self) -> bool:
        return any(len(nodes) > 0 for nodes in self._node_store.values())

    def get_all_nodes(self) -> List[BaseNode]:
        return_nodes: List[BaseNode] = []
        for nodes in self._node_store.values():
            return_nodes.extend(nodes)
        return return_nodes

    def get_ingested_nodes(self) -> List[BaseNode]:
        return_nodes: List[BaseNode] = []
        for file in self._ingested_file:
            return_nodes.extend(self._node_store.get(file, []))
        return return_nodes

    def get_ingested_summary(self) -> dict[str, Any]:
        files = list(self._ingested_file)
        chunk_count = sum(len(self._node_store.get(f, [])) for f in files)
        return {
            "file_count": len(files),
            "files": files,
            "chunk_count": chunk_count,
        }
