import pickle
from io import BytesIO
from typing import Any


class MinioDocumentStore:
    def __init__(self, minio_loader) -> None:
        self.minio_loader = minio_loader

    def save_pickle(self, data: Any, s3_path: str) -> None:
        buffer = BytesIO()
        pickle.dump(data, buffer)
        data_length = buffer.tell()
        buffer.seek(0)

        self.minio_loader.upload_object_from_stream(
            s3_path=s3_path,
            data_stream=buffer,
            data_length=data_length,
        )

    def load_pickle(self, s3_path: str) -> Any:
        buffer = self.minio_loader.download_object_as_stream(s3_path)
        return pickle.load(buffer)