from typing import Any, Dict, List, Tuple
import threading

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.config.rag_settings import SETTINGS
from src.agents.rags.infrastructure.embeddings.embeddings import embedding_service


def _format_docs_qdrant(payloads: List[Dict[str, Any]], scores: List[float] | None = None) -> str:
    """Format Qdrant search results for display."""
    formatted = []
    for idx, payload in enumerate(payloads):
        # Extract content from payload
        content = payload.get("content", "").strip()
        if not content:
            # Fallback to other fields if content is empty
            content = str(payload).strip()
        
        if scores:
            content += f" [score={scores[idx]:.4f}]"
        formatted.append(content)
    
    return "\n\n".join(formatted) if formatted else "No relevant documents found."


class QdrantClientService:
    """Runtime query service for Qdrant vector store.
    
    Mirrors ChromaClientService interface but uses Qdrant as backend.
    Suitable for production RAG pipelines using Qdrant for indexing.
    """
    
    def __init__(self, collection_name: str = "rag-documents"):
        """Initialize Qdrant client (lazy connection).
        
        Args:
            collection_name: Qdrant collection to query (default: rag-documents)
        """
        self.client = None
        self.collection_name = collection_name
        self.embedding_service = embedding_service
        self._lock = threading.Lock()
        self._persist_dir = str(SETTINGS.CHROMA_PERSIST_DIR) if hasattr(SETTINGS, 'CHROMA_PERSIST_DIR') else "storage/qdrant"

    def _connect(self):
        """Lazy initialization of Qdrant client with thread safety."""
        with self._lock:
            if self.client is None:
                self.client = QdrantClient(path=self._persist_dir)

    def retrieve_vector(
        self,
        query: str,
        top_k: int = 3,
        with_score: bool = False,
        metadata_filter: Dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> str:
        """Retrieve documents from Qdrant using semantic search.
        
        Args:
            query: Search query text
            top_k: Number of documents to retrieve (default: 3)
            with_score: Include similarity scores in output (default: False)
            metadata_filter: Qdrant filter for metadata (optional)
            min_score: Minimum similarity score threshold (optional)
        
        Returns:
            Formatted string of retrieved documents with optional scores
        """
        if self.client is None:
            self._connect()

        try:
            # Embed the query
            query_vector = self.embedding_service.embed_query(query)

            # Build Qdrant search request
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=metadata_filter,
                limit=top_k,
                score_threshold=min_score,  # Qdrant uses score_threshold for min score
            )

            # Handle no results
            if not search_result:
                return "No relevant documents found."

            # Extract scores and payloads
            scores = []
            payloads = []
            
            for scored_point in search_result:
                scores.append(scored_point.score)
                payloads.append(scored_point.payload)

            # Return formatted results
            if with_score or min_score is not None:
                return _format_docs_qdrant(payloads, scores)
            else:
                return _format_docs_qdrant(payloads)

        except Exception as exc:
            return f"Error retrieving documents: {str(exc)}"

    def collection_exists(self) -> bool:
        """Check if the target collection exists in Qdrant.
        
        Returns:
            True if collection exists, False otherwise
        """
        if self.client is None:
            self._connect()
        
        try:
            return self.client.collection_exists(self.collection_name)
        except Exception:
            return False

    def get_collection_info(self) -> Dict[str, Any] | None:
        """Get collection metadata and statistics.
        
        Returns:
            Collection info dict or None if error/not exists
        """
        if self.client is None:
            self._connect()
        
        try:
            if not self.collection_exists():
                return None
            
            collection_info = self.client.get_collection(self.collection_name)
            return {
                "name": collection_info.config.get("name", self.collection_name),
                "vectors_count": collection_info.points_count,
                "vector_size": getattr(collection_info.config.get("vectors_config"), "size", None),
            }
        except Exception:
            return None
