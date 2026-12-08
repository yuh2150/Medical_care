"""OCR a declared rendition of real licensed text, never pretend it is an original scan."""

from __future__ import annotations

import json
import textwrap
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from medical_ai.rag.domain.knowledge import KnowledgeSource
from medical_ai.rag.infrastructure.parsers.paddle_ocr import PaddleOcrFallback
from medical_ai.rag.infrastructure.sources import parse_source
from scripts.project_status import record_task


def distance(left, right):
    prior = list(range(len(right) + 1))
    for i, first in enumerate(left, 1):
        row = [i]
        for j, second in enumerate(right, 1):
            row.append(min(row[-1] + 1, prior[j] + 1, prior[j - 1] + (first != second)))
        prior = row
    return prior[-1]


def main() -> None:
    output = Path("artifacts/evidence/knowledge_ocr")
    output.mkdir(parents=True, exist_ok=True)
    criteria = [
        "Actual OCR engine executes",
        "Reference is exact text from retained licensed publisher source",
        "Rendition provenance disclosed",
        "Measured output/error retained; no clinical OCR claim",
    ]
    record_task("kb_actual_ocr", "IN_PROGRESS", acceptance=criteria)
    manifest = json.loads(Path("artifacts/knowledge/v2/manifest.json").read_text(encoding="utf-8"))
    source = next(row for row in manifest["records"] if row["source_id"] == "medline-diabetes")
    reference = Path(source["text_path"]).read_text(encoding="utf-8")[:650]
    lines = textwrap.wrap(" ".join(reference.split()), width=90)
    image = Image.new("RGB", (1450, max(300, len(lines) * 38 + 80)), "white")
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 26)
    canvas = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        canvas.text((30, 30 + i * 38), line, fill="black", font=font)
    path = output / "licensed-source-rendition.png"
    image.save(path)
    pdf_path = output / "licensed-source-rendition.pdf"
    image.save(pdf_path, "PDF", resolution=150)
    provenance = {
        "source_url": source["url"],
        "source_text_sha256": source["text_sha256"],
        "license_id": source["license_id"],
        "source_is_original_scan": False,
        "rendition_method": "Unmodified first 650 source characters rendered with Arial for an engineering OCR test",
        "image_sha256": sha256(path.read_bytes()).hexdigest(),
        "reference_text": reference,
    }
    try:
        observed = PaddleOcrFallback(language="en").extract_text(content=path.read_bytes(), source_name=path.name)
        if not observed.strip():
            raise RuntimeError("OCR produced no text")
        expected_words = " ".join(reference.split()).casefold().split()
        actual_words = " ".join(observed.split()).casefold().split()
        pdf_source = KnowledgeSource(
            "medline-diabetes-rendition",
            source["url"],
            source["publisher"],
            "en",
            source["specialty"],
            source["license_id"],
            source["license_url"],
            source["attribution"],
            parser="pdf",
            rights_verified=True,
        )
        pdf_text, pdf_meta = parse_source(pdf_source, pdf_path.read_bytes(), ocr=PaddleOcrFallback(language="en"))
        if not pdf_meta.get("ocr_applied") or len(pdf_text.strip()) < 200:
            raise RuntimeError("Automatic publisher PDF OCR fallback failed")
        provenance.update(
            observed_text=observed,
            word_error_rate=distance(expected_words, actual_words) / len(expected_words),
            validation_scope="single clean rendered page, not scanned medical document validation",
            automatic_pdf_fallback={
                "pdf_sha256": sha256(pdf_path.read_bytes()).hexdigest(),
                "metadata": pdf_meta,
                "observed_text": pdf_text,
                "word_error_rate": distance(expected_words, pdf_text.casefold().split()) / len(expected_words),
            },
        )
        status = "COMPLETED"
        blockers = []
    except Exception as exc:  # noqa: BLE001 - record actual optional-engine failure, never fabricate OCR output
        provenance.update(exception=type(exc).__name__, reason=str(exc)[:600])
        status, blockers = "BLOCKED", ["Actual OCR engine dependency or model unavailable"]
    evidence = output / "result.json"
    evidence.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    record_task(
        "kb_actual_ocr",
        status,
        acceptance=criteria,
        evidence=[str(evidence), str(path), str(pdf_path)],
        blockers=blockers,
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in provenance.items()
                if k not in {"reference_text", "observed_text", "automatic_pdf_fallback"}
            },
            ensure_ascii=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
