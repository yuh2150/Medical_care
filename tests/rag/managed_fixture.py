"""Isolated HTTP fixture: real canonical pipeline, SQLite and local Qdrant.

Only object transport/parser/embedding are deterministic substitutes. No
developer .env, patient data or external model services are accessed.
"""
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from medical_ai.api.api.rag import router
from medical_ai.platform.persistence.migrations import upgrade_database
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from medical_ai.rag.infrastructure.storage.s3_documents import S3RagDocumentStorage
from tests.rag.test_canonical_runtime import build_service


class MemoryObjects:
    def __init__(self):
        self.items = {}

    def uri_for_key(self, key):
        return 's3://managed-test/' + key

    def put_bytes(self, content, key, content_type=None):
        uri = self.uri_for_key(key)
        self.items[uri] = content
        return uri

    def get_bytes(self, uri):
        return self.items[uri]

    def exists(self, uri):
        return uri in self.items

    def delete(self, uri):
        self.items.pop(uri, None)


def make_service():
    service = build_service(knowledge_classification='restricted')
    service._repository = PostgresDocumentRepository('sqlite://', engine=create_engine(
        'sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool))
    with service._repository._engine.connect() as connection:
        connection.execute(text('PRAGMA foreign_keys=ON'))
    upgrade_database(service._repository._engine)
    service._storage = S3RagDocumentStorage(MemoryObjects())
    return service


def make_app():
    app = FastAPI()
    service = make_service()
    app.state.container = SimpleNamespace(rag_service=service)
    app.include_router(router)

    @app.get('/health')
    def health():
        return {'status': 'ready', 'instance': str(uuid4())}

    return app


if __name__ == '__main__':
    import os

    import uvicorn
    uvicorn.run(make_app(), host='127.0.0.1', port=int(os.environ['MANAGED_TEST_PORT']), log_level='error')
