from typing import Any, Dict, List, Tuple
import threading

from langchain.schema.document import Document
from langchain_chroma import Chroma

from src.config.rag_settings import SETTINGS
from src.agents.rags.infrastructure.embeddings.embeddings import embedding_service


def _format_docs(docs: List[Document], scores: List[float] | None = None) -> str:
    formatted = []
    for idx, doc in enumerate(docs):
        content = doc.page_content.strip()
        if scores:
            content += f" [score={scores[idx]:.4f}]"
        formatted.append(content)
    return "\n\n".join(formatted)


class ChromaClientService:
    def __init__(self):
        self.client = None
        self.embedding_service = embedding_service
        self._lock = threading.Lock()

    def _connect(self):
        with self._lock:
            if self.client is None:
                persist_dir = SETTINGS.CHROMA_PERSIST_DIR
                self.client = Chroma(
                    collection_name=SETTINGS.CHROMA_COLLECTION_NAME,
                    persist_directory=str(persist_dir),
                    embedding_function=self.embedding_service,
                )

    def retrieve_vector(
        self,
        query: str,
        top_k: int = 3,
        with_score: bool = False,
        metadata_filter: Dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> str:

        if self.client is None:
            self._connect()

        if with_score or min_score is not None:
            docs_with_scores: List[Tuple[Document, float]] = self.client.similarity_search_with_score(
                query, k=top_k, filter=metadata_filter
            )
            if not docs_with_scores:
                return "No relevant documents found."
            
            if min_score is not None:
                docs_with_scores = [ds for ds in docs_with_scores if ds[1] >= min_score]
                
            if not docs_with_scores:
                return "No relevant documents found matching the minimum score."

            try:
                docs, scores = zip(*docs_with_scores)
                return _format_docs(list(docs), list(scores))
            except ValueError:
                return "No relevant documents found."

        docs: List[Document] = self.client.similarity_search(query, k=top_k, filter=metadata_filter)
        if not docs:
            return "No relevant documents found."
        return _format_docs(docs)
