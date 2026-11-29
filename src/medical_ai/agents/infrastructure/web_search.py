"""Untrusted public-search adapter; it never interprets search content as instructions."""
from __future__ import annotations

import re
from datetime import UTC, datetime
from urllib.parse import urlencode

import requests

from medical_ai.agents.application.ports import PublicSearchPort


class DuckDuckGoSearchAdapter(PublicSearchPort):
    def __init__(self, *, timeout_seconds: float = 5, allow_domains: tuple[str, ...] = ("who.int", "cdc.gov", "fda.gov", "nih.gov", "pubmed.ncbi.nlm.nih.gov"), session=None) -> None:
        self._timeout, self._allow_domains, self._session = timeout_seconds, allow_domains, session or requests.Session()

    def search(self, *, query: str, max_results: int) -> list[dict]:
        # Instant Answer is a conservative, dependency-free DuckDuckGo endpoint.
        response = self._session.get("https://api.duckduckgo.com/?" + urlencode({"q": query, "format": "json", "no_html": 1}), timeout=self._timeout)
        response.raise_for_status()
        payload = response.json()
        candidates = ([{"Text": payload.get("AbstractText"), "FirstURL": payload.get("AbstractURL")}]
                      + list(payload.get("RelatedTopics", [])))
        results = []
        for item in candidates:
            url, text = item.get("FirstURL"), item.get("Text")
            if not url or not text or not any(domain in url for domain in self._allow_domains):
                continue
            results.append({"title": text[:160], "url": url, "snippet": text, "source": "DuckDuckGo",
                            "retrieved_at": datetime.now(UTC).isoformat(), "untrusted": True})
            if len(results) >= max_results:
                break
        return results


def contains_phi(value: str) -> bool:
    return bool(
        re.search(
            r"\b(?:\d{3}-\d{2}-\d{4}|\d{9,}|mrn\s*[:#]?\s*\w+|patient\s+\w+@)\b",
            value,
            re.IGNORECASE,
        )
    )
