from __future__ import annotations

from abc import ABC, abstractmethod
from io import BytesIO
from typing import BinaryIO


class DocumentsStore(ABC):
	"""Contract for object storage used by RAG document ingestion/retrieval."""

	@abstractmethod
	def upload_stream(
		self,
		s3_path: str,
		data_stream: BinaryIO,
		data_length: int,
		content_type: str = "application/octet-stream",
	) -> str: ...

	@abstractmethod
	def upload_bytes(
		self,
		s3_path: str,
		data: bytes,
		content_type: str = "application/octet-stream",
	) -> str: ...

	@abstractmethod
	def download_as_stream(self, s3_path: str) -> BytesIO: ...

	@abstractmethod
	def download_as_bytes(self, s3_path: str) -> bytes: ...

	@abstractmethod
	def exists(self, s3_path: str) -> bool: ...
