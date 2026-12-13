"""Shared URL validation; never accept credentials embedded in an inference URL."""
from urllib.parse import urlsplit, urlunsplit


def openai_base_url(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Inference base URL must be HTTP(S) without credentials, query or fragment")
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
