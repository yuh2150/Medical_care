"""Bounded allowlisted publisher fetching, extraction and per-document rights checks."""

from __future__ import annotations

import io
import re
import time
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree as ET

import requests
from bs4 import BeautifulSoup

from medical_ai.rag.application.ports import OcrPort
from medical_ai.rag.domain.knowledge import KnowledgeSource, clean_knowledge_text

HOSTS = frozenset(
    {
        "www.cancer.gov",
        "medlineplus.gov",
        "www.cdc.gov",
        "www.who.int",
        "iris.who.int",
        "cdn.who.int",
        "moh.gov.vn",
        "www.moh.gov.vn",
        "pmc.ncbi.nlm.nih.gov",
        "www.ncbi.nlm.nih.gov",
        "www.ebi.ac.uk",
        "europepmc.org",
        "vnpa.moh.gov.vn",
        "www.vnpa.moh.gov.vn",
    }
)


def verify_publisher_policy(source: KnowledgeSource, policy: bytes, extracted: dict) -> None:
    value = re.sub(r"\s+", " ", BeautifulSoup(policy, "html.parser").get_text(" ", strip=True)).casefold()
    if source.publisher == "CDC" and source.parser == "pdf":
        notice = extracted.get("document_license_text", "")
        if "public domain" not in notice or "copyright free" not in notice:
            raise PermissionError("CDC PDF rights evidence missing")
        return
    required = {
        "MedlinePlus": ("public domain", "summaries on health topic pages"),
        "NCI": ("all text within national cancer institute", "free of copyright"),
        "CDC": ("public domain", "attribution"),
        "Vietnam Ministry of Health": ("ghi rõ nguồn", "lại thông tin"),
    }
    if source.publisher in required and not all(term in value for term in required[source.publisher]):
        raise PermissionError("Publisher reuse policy changed; renewed rights review required")
    if source.publisher in {"WHO", "PMC"} and not extracted.get("document_license_text"):
        raise PermissionError("Per-document licence evidence missing")


def fetch_publisher(
    url: str, *, session: requests.Session | None = None, attempts: int = 3, max_bytes: int = 20 * 1024 * 1024
) -> tuple[bytes, dict]:
    client = session or requests.Session()
    for attempt in range(attempts):
        target = url
        try:
            for _redirect in range(5):
                parsed = urlparse(target)
                if (
                    parsed.scheme != "https"
                    or parsed.hostname not in HOSTS
                    or parsed.username
                    or parsed.password
                    or parsed.port not in (None, 443)
                ):
                    raise ValueError("Publisher URL is not allowlisted HTTPS")
                with client.get(
                    target,
                    timeout=(10, 60),
                    allow_redirects=False,
                    stream=True,
                    headers={"User-Agent": "MedicalCare-KnowledgeResearch/2.0"},
                ) as response:
                    if response.is_redirect:
                        target = urljoin(target, response.headers["Location"])
                        continue
                    response.raise_for_status()
                    chunks, size = [], 0
                    for chunk in response.iter_content(65536):
                        size += len(chunk)
                        if size > max_bytes:
                            raise ValueError("Publisher response exceeds bounded size")
                        chunks.append(chunk)
                    return b"".join(chunks), {
                        "final_url": target,
                        "etag": response.headers.get("ETag"),
                        "last_modified": response.headers.get("Last-Modified"),
                        "attempts": attempt + 1,
                    }
            raise ValueError("Too many publisher redirects")
        except (requests.Timeout, requests.ConnectionError):
            if attempt + 1 == attempts:
                raise
            time.sleep(min(2**attempt, 4))
    raise RuntimeError("Publisher fetch did not execute")


def parse_source(source: KnowledgeSource, raw: bytes, *, ocr: OcrPort | None = None) -> tuple[str, dict]:
    extra = {}
    if source.parser == "pmc_xml":
        tree = ET.fromstring(raw)
        if tree.attrib.get("article-type") in {"retraction", "retracted-article", "expression-of-concern"}:
            raise ValueError("Retraction or expression of concern requires manual source review")
        license_node = tree.find(".//license")
        license_text = " ".join(license_node.itertext()) if license_node is not None else ""
        license_links = " ".join(license_node.attrib.values()) if license_node is not None else ""
        if license_node is not None:
            license_links += " " + " ".join(value for node in license_node.iter() for value in node.attrib.values())
        explicit_by = (
            "Creative Commons Attribution License" in license_text
            and "unrestricted use" in license_text
            and (
                "properly cited" in license_text
                or (
                    re.search(r"\bCC-BY\s+4\.0\b", license_text)
                    and "original author and source are credited" in license_text
                )
            )
        )
        restricted = re.search(
            r"non.?commercial|no.?deriv|cc.?by.?nc|cc.?by.?nd", license_text + " " + license_links, re.IGNORECASE
        )
        if restricted or ("creativecommons.org/licenses/by/" not in license_links and not explicit_by):
            raise PermissionError("PMC article is not explicitly CC-BY licensed")
        sections = tree.find(".//body")
        if sections is None:
            raise ValueError("PMC full-text body missing")
        text = "\n\n".join(" ".join(node.itertext()) for node in sections.iter("p"))
        article_ids = {
            node.attrib.get("pub-id-type"): "".join(node.itertext()).strip() for node in tree.findall(".//article-id")
        }
        title = tree.find(".//article-title")
        extra = {
            "document_license_text": license_text,
            "document_license_links": license_links,
            "doi": article_ids.get("doi"),
            "pmcid": article_ids.get("pmcid") or article_ids.get("pmc"),
            "pmid": article_ids.get("pmid"),
            "article_type": tree.attrib.get("article-type"),
            "title": " ".join(title.itertext()).strip() if title is not None else None,
            "clinical_review_status": "PENDING_REVIEW",
        }
    elif source.parser == "pdf":
        from pypdf import PdfReader

        if not raw.startswith(b"%PDF-"):
            raise ValueError("Publisher did not return a PDF; download blocked or moved")
        pages = PdfReader(io.BytesIO(raw)).pages
        text = "\n\n".join(page.extract_text() or "" for page in pages)
        needs_ocr = len(text.strip()) < 100
        if needs_ocr:
            if ocr is None:
                raise ValueError("Insufficient PDF text; OCR dependency required")
            text = ocr.extract_text(content=raw, source_name=f"{source.source_id}.pdf")
        if source.publisher == "WHO" and not ("CC BY-NC-SA 3.0 IGO" in text or "CC BY-NC-SA 3.0" in text):
            raise PermissionError("WHO PDF has no verified per-document reuse notice")
        license_start = text.find("CC BY-NC-SA")
        extra = {
            "page_count": len(pages),
            "ocr_required": needs_ocr,
            "ocr_applied": needs_ocr,
            "document_license_text": text[max(0, license_start - 600) : license_start + 1600]
            if license_start >= 0
            else None,
        }
        if source.publisher == "CDC":
            normalized = re.sub(r"\s+", " ", text).casefold()
            notice = "all materials produced by the federal government are in the public domain and are copyright free"
            if notice not in normalized:
                raise PermissionError("CDC PDF has no verified per-document public-domain notice")
            extra["document_license_text"] = normalized[normalized.index(notice) : normalized.index(notice) + 400]
    else:
        soup = BeautifulSoup(raw, "html.parser")
        body = soup.select_one(source.content_selector)
        if body is None:
            raise ValueError("Publisher content selector missing")
        for node in body.select("script,style,nav,footer,aside,figure,img,.references,.pdq-reference"):
            node.decompose()
        if source.publisher == "MedlinePlus" and ("/druginfo/" in source.url or "/ency/" in source.url):
            raise PermissionError("Licensed vendor material excluded from MedlinePlus ingestion")
        if source.publisher == "Vietnam Ministry of Health":
            footer = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).casefold()
            if "ghi rõ nguồn" not in footer or not any(
                term in footer for term in ("sử dụng", "phát hành lại thông tin")
            ):
                raise PermissionError("MOH page has no verified reuse notice")
            extra["document_reuse_notice"] = "Page permits reuse with source attribution"
        blocks = []
        for node in body.select("h1,h2,h3,h4,p,li"):
            if node.name == "p" and node.find_parent("li") is not None:
                continue
            value = node.get_text(" ", strip=True)
            if value:
                blocks.append(value)
        text = "\n\n".join(blocks) if blocks else body.get_text(" ", strip=True)
        title = soup.find("h1")
        extra["title"] = title.get_text(" ", strip=True) if title else source.source_id
    text = clean_knowledge_text(text)
    if len(text) < 200:
        raise ValueError("Insufficient extractable publisher text; OCR/review required")
    return text, extra
