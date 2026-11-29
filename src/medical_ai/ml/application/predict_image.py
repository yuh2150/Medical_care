from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from os import close
from pathlib import Path
from tempfile import mkstemp

from PIL import Image, UnidentifiedImageError

from medical_ai.application.ports import ObjectStorePort
from medical_ai.ml.domain.models import ImageInput, PredictionResult, ResolvedImage
from medical_ai.ml.domain.ports import ModelPredictorPort


class PredictImage:
    """Resolve bytes, local files, and S3/MinIO URIs before model execution."""

    def __init__(self, *, predictor: ModelPredictorPort, object_store: ObjectStorePort) -> None:
        self._predictor = predictor
        self._object_store = object_store

    def execute(self, image: ImageInput, *, request_id: str | None = None) -> PredictionResult:
        with self._resolve(image) as resolved:
            return self._predictor.predict_image(resolved, request_id=request_id)

    def resolve(self, image: ImageInput) -> Iterator[ResolvedImage]:
        """Expose the existing validated resolver for trustworthy vision workflows."""
        return self._resolve(image)

    @contextmanager
    def _resolve(self, image: ImageInput) -> Iterator[ResolvedImage]:
        if image.kind == "local_path":
            path = Path(str(image.value))
            self._validate_image(path)
            yield ResolvedImage(local_path=str(path), source_uri=None, filename=image.filename)
            return

        content = image.value if image.kind == "bytes" else self._object_store.get_bytes(str(image.value))
        if not isinstance(content, bytes):
            raise TypeError("Image content resolver returned a non-byte value")
        suffix = Path(image.filename).suffix or ".img"
        descriptor, path = mkstemp(suffix=suffix)
        close(descriptor)
        temporary_path = Path(path)
        try:
            temporary_path.write_bytes(content)
            self._validate_image(temporary_path)
            yield ResolvedImage(
                local_path=str(temporary_path),
                source_uri=str(image.value) if image.kind == "object_uri" else None,
                filename=image.filename,
            )
        finally:
            temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _validate_image(path: Path) -> None:
        try:
            with Image.open(path) as candidate:
                candidate.verify()
            with Image.open(path) as candidate:
                candidate.convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError("Invalid or unsupported image content") from exc
