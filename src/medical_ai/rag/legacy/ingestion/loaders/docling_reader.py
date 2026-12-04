from typing import List
from importlib import import_module

from langchain_core.documents import Document

from .docling_converter import create_docling_converter


class DoclingReader:
    def __init__(self, embed_model_id: str) -> None:
        try:
            docling_loader_module = import_module("langchain_docling.loader")
            docling_chunking_module = import_module("docling.chunking")
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "langchain-docling/docling dependencies are missing. "
                "Install optional dependencies to use DoclingReader."
            ) from exc

        self._docling_loader_cls = docling_loader_module.DoclingLoader
        self._export_type = docling_loader_module.ExportType
        self._hybrid_chunker_cls = docling_chunking_module.HybridChunker
        self.embed_model_id = embed_model_id
        self.converter = create_docling_converter()

    def read(self, file_path: str) -> List[Document]:
        loader = self._docling_loader_cls(
            file_path=[file_path],
            export_type=self._export_type.DOC_CHUNKS,
            converter=self.converter,
            chunker=self._hybrid_chunker_cls(tokenizer=self.embed_model_id),
        )
        return loader.load()