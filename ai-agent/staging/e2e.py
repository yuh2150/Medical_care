"""Real Next.js → NestJS → TLS → Care Agent → Core → isolated MongoDB E2E."""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".cache/care-staging"
WEB = "http://127.0.0.1:3330"
COMPOSE = [
    "docker",
    "compose",
    "--env-file",
    str(RUNTIME / "runtime.env"),
    "-f",
    str(ROOT / "ai-agent/staging/compose.yml"),
]
results = []


def checked(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=False, **kwargs)
    if result.returncode:
        raise RuntimeError("Staging operation failed; inspect local service logs without exposing credentials")
    return result.stdout


def expect(name, condition):
    if not condition:
        raise AssertionError(name)
    results.append({"case": name, "status": "passed"})


def main():
    scope = json.loads((RUNTIME / "scope.json").read_text())
    if scope != {
        "project": "medicalcare-staging",
        "database": "medicalcare_staging",
        "clinical_enabled": False,
        "training_enabled": False,
    }:
        raise RuntimeError("Staging scope mismatch")
    # Validate that the target really belongs to the isolated Compose project before writing fixtures.
    identity = checked(COMPOSE + ["ps", "-q", "api"]).strip()
    label = checked(
        ["docker", "inspect", "--format", '{{index .Config.Labels "com.docker.compose.project"}}', identity]
    ).strip()
    if label != "medicalcare-staging":
        raise RuntimeError("Refusing a non-staging container")
    # Reset only test login counters in the private staging Redis; keep the guard enabled.
    checked(COMPOSE + ["exec", "-T", "redis", "redis-cli", "EVAL",
        "for _,k in ipairs(redis.call('keys','medicalcare:auth-rate-limit:*')) do redis.call('del',k) end return 1", "0"])
    seeded = checked(
        COMPOSE + ["exec", "-T", "api", "node", "-"],
        input=(ROOT.parent / "medicalcare-core/scripts/staging/seed.cjs").read_text(encoding="utf-8"),
    )
    fixture = json.loads(seeded.strip().splitlines()[-1])
    (RUNTIME / "fixtures.json").write_text(json.dumps(fixture), encoding="utf-8")
    env = dict(line.split("=", 1) for line in (RUNTIME / "runtime.env").read_text().splitlines() if "=" in line)
    with httpx.Client(base_url=WEB, timeout=30, trust_env=False) as client:

        def request(method, path, token=None, payload=None, expected=None, headers=None):
            if expected is None:
                expected = 201 if method == "POST" and path != "/auth/login" else 200
            response = client.request(
                method,
                "/api/v1" + path,
                json=payload,
                headers={**({"Authorization": "Bearer " + token} if token else {}), **(headers or {})},
            )
            if response.status_code != expected:
                raise AssertionError(f"{method} {path}: expected {expected}, got {response.status_code}")
            return response.json().get("data") if response.content and expected < 300 else response

        expect("FE page and supported chat UI served", client.get("/ai-assistant").status_code == 200)
        request("POST", "/assistant/agent/chat", payload={"message": "hello"}, expected=401)
        expect("Unauthenticated gateway denied", True)
        tokens = {}
        for name, user in fixture["users"].items():
            data = request(
                "POST", "/auth/login", payload={"email": user["email"], "password": env["STAGING_FIXTURE_PASSWORD"]}
            )
            tokens[name] = data["accessToken"]
        expect("Real Core authentication works through FE rewrite", len(tokens) == 4)
        # Store browser-only test credential inside the ignored local runtime directory; never in evidence.
        (RUNTIME / "browser-session.json").write_text(
            json.dumps(
                {
                    "token": tokens["patient"],
                    "email": fixture["users"]["patient"]["email"],
                    "password": env["STAGING_FIXTURE_PASSWORD"],
                }
            ),
            encoding="utf-8",
        )
        for role in ("patient", "doctor", "admin"):
            catalog = request("GET", "/assistant/tools", tokens[role])
            expect(f"Clinical catalog hidden for {role}", all(item["group"] != "clinical" for item in catalog))
        request("POST", "/assistant/run", tokens["admin"], {"tool": "draft_clinical_note"}, expected=503)
        expect("Direct Core clinical bypass denied", True)
        request(
            "POST",
            "/assistant/agent/chat",
            tokens["admin"],
            {
                "message": "look up evidence",
                "action": {"tool": "medical_rag_search", "arguments": {"query": "guideline"}},
            },
            expected=503,
        )
        expect("Clinical Agent remains disabled", True)
        found = request(
            "POST",
            "/assistant/agent/chat",
            tokens["patient"],
            {
                "message": "Tìm bác sĩ",
                "action": {"tool": "search_doctors", "arguments": {"specialtyId": fixture["specialtyId"]}},
            },
        )
        expect(
            "Real doctor catalog crosses FE/Core/TLS/AI/Core",
            any(
                item.get("doctorId") == fixture["doctorId"]
                or item.get("id") == fixture["doctorId"]
                or item.get("_id") == fixture["doctorId"]
                for item in found["structured_data"]["data"]
            ),
        )
        conversation = found["conversation_id"]
        request("GET", "/assistant/agent/conversations/" + conversation, tokens["other"], expected=404)
        expect("Conversation isolation", True)
        args = {
            "doctorId": fixture["doctorId"],
            "planId": fixture["planId"],
            "date": fixture["date"],
            "timeSlot": "09:00-10:00",
        }

        def stage(tool, arguments):
            return request(
                "POST",
                "/assistant/agent/chat",
                tokens["patient"],
                {
                    "message": "Thực hiện lựa chọn",
                    "conversation_id": conversation,
                    "action": {"tool": tool, "arguments": arguments},
                },
            )

        pending = stage("book_appointment", args)
        expect("Write staged without automatic booking", pending["requires_confirmation"] is True)
        availability = request(
            "POST",
            "/assistant/run",
            tokens["patient"],
            {"tool": "check_availability", "doctorId": fixture["doctorId"], "date": fixture["date"]},
        )
        expect("Staging did not reserve a slot", args["timeSlot"] in availability["availableSlots"])
        confirm = {"confirmation_id": pending["confirmation_id"], "confirmed": True}
        request("POST", "/assistant/agent/confirm", tokens["other"], confirm, expected=404)
        expect("Confirmation owner binding", True)
        checked(COMPOSE + ["restart", "care-agent"])
        for attempt in range(40):
            try:
                persisted = request("GET", "/assistant/agent/conversations/" + conversation, tokens["patient"])
                break
            except (AssertionError, httpx.TransportError):
                if attempt == 39:
                    raise
                time.sleep(0.25)
        expect("Conversation and pending confirmation survive AI restart", bool(persisted))
        booked = request("POST", "/assistant/agent/confirm", tokens["patient"], confirm)
        appointment = booked["structured_data"].get("id") or booked["structured_data"].get("_id")
        expect("Real appointment transaction receipt", bool(appointment))
        request("POST", "/assistant/agent/confirm", tokens["patient"], confirm, expected=409)
        expect("Confirmation replay blocked", True)
        # Simulate lost response: same Core key returns the committed appointment after the AI process boundary.
        replay = request(
            "POST",
            "/assistant/run",
            tokens["patient"],
            {"tool": "book_appointment", **args, "confirmed": True},
            expected=201,
            headers={"Idempotency-Key": pending["confirmation_id"]},
        )
        expect("Durable Core idempotency receipt", replay["id"] == appointment)
        request(
            "POST",
            "/assistant/run",
            tokens["patient"],
            {"tool": "book_appointment", **args, "timeSlot": "11:00-12:00", "confirmed": True},
            expected=409,
            headers={"Idempotency-Key": pending["confirmation_id"]},
        )
        expect("Same idempotency key cannot change payload", True)
        request(
            "POST",
            "/assistant/run",
            tokens["other"],
            {"tool": "get_appointment", "appointmentId": appointment},
            expected=403,
        )
        expect("Cross-patient appointment access denied", True)
        moved = stage("reschedule_appointment", {**args, "appointmentId": appointment, "timeSlot": "10:00-11:00"})
        request(
            "POST",
            "/assistant/agent/confirm",
            tokens["patient"],
            {"confirmation_id": moved["confirmation_id"], "confirmed": True},
        )
        availability = request(
            "POST",
            "/assistant/run",
            tokens["patient"],
            {"tool": "check_availability", "doctorId": fixture["doctorId"], "date": fixture["date"]},
        )
        expect(
            "Reschedule atomically releases old and reserves new slot",
            "09:00-10:00" in availability["availableSlots"] and "10:00-11:00" not in availability["availableSlots"],
        )
        cancelled = stage("cancel_appointment", {"appointmentId": appointment})
        response = request(
            "POST",
            "/assistant/agent/confirm",
            tokens["patient"],
            {"confirmation_id": cancelled["confirmation_id"], "confirmed": True},
        )
        expect("Cancellation committed by Core", response["structured_data"]["status"] == "cancelled")
        concurrent_payload = {"tool": "book_appointment", **args, "timeSlot": "11:00-12:00", "confirmed": True}
        concurrent_key = "staging-concurrent-" + fixture["planId"]

        def concurrent_book(_):
            return request("POST", "/assistant/run", tokens["patient"], concurrent_payload,
                           headers={"Idempotency-Key": concurrent_key})

        with ThreadPoolExecutor(max_workers=2) as pool:
            receipts = list(pool.map(concurrent_book, range(2)))
        expect("Concurrent identical Core requests return one appointment", receipts[0]["id"] == receipts[1]["id"])
        request("POST", "/assistant/run", tokens["patient"],
                {"tool": "cancel_appointment", "appointmentId": receipts[0]["id"], "confirmed": True})
        emergency_pending = stage("book_appointment", {**args, "timeSlot": "11:00-12:00"})
        emergency = request(
            "POST",
            "/assistant/agent/chat",
            tokens["patient"],
            {"message": "Tôi đau ngực", "conversation_id": conversation},
        )
        expect("Emergency preempts booking", emergency["status"] == "emergency")
        request(
            "POST",
            "/assistant/agent/confirm",
            tokens["patient"],
            {"confirmation_id": emergency_pending["confirmation_id"], "confirmed": True},
            expected=409,
        )
        expect("Emergency blocks outstanding confirmation", True)
        request("DELETE", "/assistant/agent/conversations/" + conversation, tokens["patient"])
        request("GET", "/assistant/agent/conversations/" + conversation, tokens["patient"], expected=404)
        expect("Conversation deletion invalidates state", True)
    report = {
        "scope": scope,
        "upstream_mocks": False,
        "clinical_enabled": False,
        "training_executed": False,
        "production_touched": False,
        "passed": len(results),
        "cases": results,
    }
    (RUNTIME / "e2e-results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Staging E2E: {len(results)} cases passed; real HTTP/Core/AI/Mongo, no upstream mocks.")


if __name__ == "__main__":
    main()
