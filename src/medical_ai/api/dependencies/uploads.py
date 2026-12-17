from __future__ import annotations

import warnings
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

IMAGE_LIMIT = 10 * 1024 * 1024
DOCUMENT_LIMIT = 20 * 1024 * 1024
PDF_PAGE_LIMIT = 100
IMAGE_FORMATS = {"JPEG": ("image/jpeg", ".jpg"), "PNG": ("image/png", ".png"), "WEBP": ("image/webp", ".webp")}
DOCUMENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}


async def read_limited(file: UploadFile, limit: int) -> bytes:
    content = bytearray()
    while chunk := await file.read(min(1024 * 1024, limit + 1 - len(content))):
        content.extend(chunk)
        if len(content) > limit:
            raise HTTPException(status_code=413, detail="Upload exceeds size limit")
    if not content:
        raise HTTPException(status_code=400, detail="Empty upload")
    return bytes(content)


async def validated_image(file: UploadFile, *, require_color: bool = False) -> tuple[bytes, str, str]:
    content = await read_limited(file, IMAGE_LIMIT)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as image:
                image_format = image.format
                if require_color and image.mode not in {"RGB", "RGBA"}:
                    raise ValueError("Unsupported image modality")
                if image.width > 10_000 or image.height > 10_000 or image.width * image.height > 40_000_000:
                    raise ValueError("Image dimensions exceed limit")
                image.verify()
            with Image.open(BytesIO(content)) as image:
                sanitized = (ImageOps.exif_transpose(image) if require_color else image).convert("RGB")
                sanitized.load()
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:
        raise HTTPException(status_code=400, detail="Invalid image content") from exc
    if image_format not in IMAGE_FORMATS:
        raise HTTPException(status_code=400, detail="Unsupported image format")
    mime, suffix = IMAGE_FORMATS[image_format]
    if file.content_type != mime:
        raise HTTPException(status_code=400, detail="Image media type does not match content")
    output = BytesIO()
    save_options = {"quality": 95} if image_format in {"JPEG", "WEBP"} else {}
    sanitized.save(output, format=image_format, **save_options)
    return output.getvalue(), mime, suffix


async def validated_skin_image(file: UploadFile) -> tuple[bytes, str, str]:
    """Vision inference accepts color raster images only; document OCR remains unaffected."""
    return await validated_image(file, require_color=True)


async def _validated_document_with_pages(file: UploadFile) -> tuple[bytes, str, str, int]:
    name = PurePosixPath((file.filename or "").replace("\\", "/")).name
    suffix = PurePosixPath(name).suffix.lower()
    expected = DOCUMENT_TYPES.get(suffix)
    if not name or not expected or file.content_type != expected:
        raise HTTPException(status_code=400, detail="Unsupported document type")
    content = await read_limited(file, DOCUMENT_LIMIT)
    page_count = 1
    if suffix == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Invalid PDF content")
        try:
            page_count = len(PdfReader(BytesIO(content), strict=False).pages)
            if page_count < 1 or page_count > PDF_PAGE_LIMIT:
                raise ValueError("PDF page count exceeds policy")
        except (PdfReadError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid or unsupported PDF content") from exc
    if suffix == ".txt":
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="Text document must be UTF-8") from exc
        if b"\x00" in content:
            raise HTTPException(status_code=400, detail="Invalid text content")
    if suffix == ".docx":
        if not content.startswith(b"PK\x03\x04"):
            raise HTTPException(status_code=400, detail="Invalid DOCX content")
        try:
            with ZipFile(BytesIO(content)) as archive:
                entries = archive.infolist()
                if (
                    len(entries) > 2000
                    or sum(entry.file_size for entry in entries) > 100 * 1024 * 1024
                    or "[Content_Types].xml" not in archive.namelist()
                    or "word/document.xml" not in archive.namelist()
                ):
                    raise ValueError("Invalid DOCX structure")
        except (BadZipFile, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid DOCX content") from exc
    return content, expected, name, page_count


async def validated_document(file: UploadFile) -> tuple[bytes, str, str]:
    content, expected, name, _ = await _validated_document_with_pages(file)
    return content, expected, name


async def validated_medical_document(file: UploadFile) -> tuple[bytes, str, str, int]:
    """Accept only bounded PDF or verified raster images for document analysis."""
    content_type = file.content_type or ""
    if content_type == "application/pdf":
        return await _validated_document_with_pages(file)
    if content_type in {item[0] for item in IMAGE_FORMATS.values()}:
        content, mime, suffix = await validated_image(file)
        name = PurePosixPath((file.filename or f"upload{suffix}").replace("\\", "/")).name
        if not name:
            raise HTTPException(status_code=400, detail="Invalid upload name")
        return content, mime, name, 1
    raise HTTPException(status_code=400, detail="Only PDF and supported images are accepted")
