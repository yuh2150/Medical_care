"""Fixed Core endpoints only. Credentials live for one HTTP request, never in state."""

from __future__ import annotations

import ssl
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx


class CoreError(Exception):
    def __init__(self, code: str, status: int = 502):
        self.code, self.status = code, status
        super().__init__(code)


@dataclass(frozen=True)
class Actor:
    subject: str
    role: str


class CoreClient:
    def __init__(
        self,
        origin: str,
        *,
        client: httpx.Client | None = None,
        allow_local_http: bool = False,
        ca_file: str | None = None,
    ):
        parsed = urlparse(origin)
        local = allow_local_http and parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "core"}
        if (
            (parsed.scheme != "https" and not local)
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or (parsed.query or parsed.fragment or parsed.path.rstrip("/"))
        ):
            raise ValueError("CORE_ORIGIN must be a trusted HTTPS origin without path or credentials")
        self.origin = origin.rstrip("/")
        self.client = client or httpx.Client(
            timeout=httpx.Timeout(20, connect=3),
            follow_redirects=False,
            trust_env=False,
            verify=ssl.create_default_context(cafile=ca_file),
        )

    def close(self):
        self.client.close()

    def request(
        self, method: str, path: str, token: str, payload: dict | None = None, idempotency_key: str | None = None
    ):
        if (method, path) not in {
            ("GET", "/auth/profile"),
            ("POST", "/assistant/run"),
            ("GET", "/assistant/reviews"),
        } and not (
            method == "POST"
            and path.startswith("/assistant/reviews/")
            and path.endswith("/decision")
            and len(path.split("/")) == 5
            and len(path.split("/")[3]) == 24
            and all(c in "0123456789abcdefABCDEF" for c in path.split("/")[3])
        ):
            raise CoreError("endpoint_not_allowed", 403)
        try:
            response = self.client.request(
                method,
                self.origin + "/api/v1" + path,
                json=payload,
                headers={
                    "Authorization": "Bearer " + token,
                    **({"Idempotency-Key": idempotency_key} if idempotency_key else {}),
                },
                follow_redirects=False,
            )
            if response.status_code >= 300:
                status = (
                    response.status_code if response.status_code in {400, 401, 403, 404, 409, 422, 429, 503} else 502
                )
                raise CoreError("core_rejected_request", status)
            envelope = response.json()
            if not isinstance(envelope, dict) or envelope.get("success") is not True or "data" not in envelope:
                raise CoreError("core_invalid_contract")
            return envelope["data"]
        except httpx.TimeoutException:
            raise CoreError("core_timeout_outcome_unknown", 504) from None
        except (httpx.HTTPError, ValueError):
            raise CoreError("core_unavailable") from None

    def authenticate(self, token: str) -> Actor:
        profile = self.request("GET", "/auth/profile", token)
        if (
            not isinstance(profile, dict)
            or not isinstance(profile.get("id"), str)
            or (profile.get("role") not in {"customer", "doctor", "admin"} or profile.get("status") != "active")
        ):
            raise CoreError("core_identity_invalid", 401)
        return Actor(profile["id"], profile["role"])

    def run(
        self, tool: str, arguments: dict, token: str, *, confirmed: bool = False, idempotency_key: str | None = None
    ):
        # No automatic retry, including POSTs representing reads. Unknown write outcomes are terminal locally.
        result = self.request(
            "POST",
            "/assistant/run",
            token,
            {
                **arguments,
                "tool": tool,
                **({"confirmed": True} if confirmed else {}),
            },
            idempotency_key=idempotency_key,
        )
        if not isinstance(result, (dict, list)):
            raise CoreError("core_invalid_tool_output")
        if tool in {"book_appointment", "reschedule_appointment", "cancel_appointment"} and (
            not isinstance(result, dict)
            or not (result.get("id") or result.get("_id"))
            or (result.get("status") not in {"pending", "confirmed", "cancelled"})
        ):
            raise CoreError("core_invalid_write_receipt")
        return result
