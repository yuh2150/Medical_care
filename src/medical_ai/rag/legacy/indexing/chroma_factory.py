from __future__ import annotations

import chromadb


class ChromaFactory:
    """Small compatibility factory for chromadb collections."""

    def create(self, collection_name: str, persist_directory: str):
        client = chromadb.PersistentClient(path=persist_directory)
        try:
            return client.get_collection(name=collection_name)
        except chromadb.errors.NotFoundError:
            return client.create_collection(name=collection_name)