"""Execution gates are checked before importing any ML components or contacting stores."""
import os


def require_training_enabled():
    if os.getenv('MEDICALCARE_TRAINING_ENABLED', 'false').lower() != 'true':
        raise RuntimeError('Training execution is disabled; no pipeline stage was started')


def require_ingestion_enabled():
    if os.getenv('MEDICALCARE_RAG_INGESTION_ENABLED', 'false').lower() != 'true':
        raise RuntimeError('RAG ingestion execution is disabled; no document was uploaded')
