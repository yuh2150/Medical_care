from __future__ import annotations

from importlib import import_module
from typing import Any


def create_docling_converter() -> Any:
    try:
        doc_converter = import_module("docling.document_converter")
        base_models = import_module("docling.datamodel.base_models")
        pipeline_options = import_module("docling.datamodel.pipeline_options")
        pypdf_backend = import_module("docling.backend.pypdfium2_backend")
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "docling is not installed. Install docling extras to use DoclingReader."
        ) from exc

    DocumentConverter = doc_converter.DocumentConverter
    PdfFormatOption = doc_converter.PdfFormatOption
    InputFormat = base_models.InputFormat
    PdfPipelineOptions = pipeline_options.PdfPipelineOptions
    TableFormerMode = pipeline_options.TableFormerMode
    PyPdfiumDocumentBackend = pypdf_backend.PyPdfiumDocumentBackend

    pdf_pipeline_options = PdfPipelineOptions()
    pdf_pipeline_options.do_ocr = False
    pdf_pipeline_options.do_table_structure = True
    pdf_pipeline_options.table_structure_options.do_cell_matching = True
    pdf_pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pdf_pipeline_options,
                backend=PyPdfiumDocumentBackend,
            ),
            InputFormat.DOCX: None,
        }
    )