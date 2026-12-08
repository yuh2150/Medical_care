"""Download text-only NCI PDQ sources with retained publisher reuse evidence."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from scripts.project_status import record_task

POLICY = "https://www.cancer.gov/policies/copyright-reuse"
SOURCES = [
    "https://www.cancer.gov/types/skin/patient/skin-prevention-pdq",
    "https://www.cancer.gov/types/skin/patient/skin-screening-pdq",
    "https://www.cancer.gov/types/skin/patient/skin-treatment-pdq",
]


def download(url: str) -> bytes:
    response = requests.get(url, timeout=(10, 90), headers={"User-Agent": "MedicalCare-Research-Corpus/1.0"})
    response.raise_for_status()
    if response.url.split("/")[2] != "www.cancer.gov":
        raise ValueError("Unexpected source redirect")
    return response.content


def main() -> None:
    output = Path("artifacts/corpus/nci_pdq_v1")
    output.mkdir(parents=True, exist_ok=True)
    criteria = [
        "Real publisher text downloaded",
        "Publisher license retained",
        "Source URL/date/SHA256 retained",
        "Exclude images, third-party references and trademarks",
        "No invented clinical approval",
    ]
    record_task("medical_corpus_seed", "IN_PROGRESS", acceptance=criteria)
    policy = download(POLICY)
    policy_text = BeautifulSoup(policy, "html.parser").get_text(" ", strip=True)
    if "all text within National Cancer Institute" not in policy_text or "free of copyright" not in policy_text:
        raise ValueError("Publisher reuse terms require manual review")
    (output / "publisher_reuse_policy.html").write_bytes(policy)
    records = []
    for url in SOURCES:
        raw = download(url)
        soup = BeautifulSoup(raw, "html.parser")
        body = soup.select_one("#cgvBody") or soup.select_one("article")
        if body is None:
            raise ValueError("Publisher article selector changed")
        for item in body.select("script,style,figure,img,table,nav,aside,.reference,.references,.pdq-reference"):
            item.decompose()
        paragraphs = []
        # Restrict to the medical overview. Treatment recommendations, citations and
        # embedded licensed images are not copied into this educational seed.
        for tag in body.find_all(["h2", "h3", "p", "li"]):
            text = tag.get_text(" ", strip=True)
            if (
                tag.name == "h2"
                and len(" ".join(paragraphs)) > 700
                and any(
                    value in text.lower()
                    for value in ("about this", "references", "changes to", "permission", "risk factors", "treatment")
                )
            ):
                break
            if len(text) > 20 and "©" not in text and "[" not in text and "†" not in text:
                paragraphs.append(text)
            if len(" ".join(paragraphs)) > 12000:
                break
        text = "\n\n".join(dict.fromkeys(paragraphs))
        if len(text) < 500:
            raise ValueError("Insufficient publisher text extracted")
        key = url.rsplit("/", 1)[-1]
        (output / f"{key}.html").write_bytes(raw)
        path = output / f"{key}.txt"
        path.write_text(text, encoding="utf-8")
        records.append(
            {
                "source_url": url,
                "publisher": "National Cancer Institute",
                "local_path": str(path),
                "retrieved_at": datetime.now(UTC).isoformat(),
                "raw_sha256": sha256(raw).hexdigest(),
                "text_sha256": sha256(text.encode()).hexdigest(),
                "characters": len(text),
                "reuse_basis": "NCI copyright-free text under publisher reuse policy; text only",
                "license_url": POLICY,
                "attribution": f"Source: National Cancer Institute, {url}",
                "clinical_review_status": "PENDING_REVIEW",
                "approval_status": "draft",
                "classification": "restricted",
                "scope": "educational dermatology seed, not comprehensive corpus",
            }
        )
    manifest = output / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sources": records,
                "policy_sha256": sha256(policy).hexdigest(),
                "no_clinical_approval_claimed": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    record_task(
        "medical_corpus_seed",
        "COMPLETED",
        acceptance=criteria,
        evidence=[str(manifest), str(output / "publisher_reuse_policy.html")],
        details={"sources": len(records), "corpus_release": "PENDING_REVIEW"},
    )
    print(json.dumps({"sources": len(records), "characters": sum(r["characters"] for r in records)}))


if __name__ == "__main__":
    main()
