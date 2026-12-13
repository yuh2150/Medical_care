"""Verify a pending synthetic booking survives a service rebuild with the same state volume."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".cache/care-staging"
PENDING = RUNTIME / "refactor-pending.json"
COMPOSE = [
    "docker", "compose", "--env-file", str(RUNTIME / "runtime.env"),
    "--env-file", str(ROOT / ".cache/litellm-staging/compose.env"),
    "--env-file", str(RUNTIME / "chat.env"),
    "-f", str(ROOT / "ai-agent/staging/compose.yml"),
    "-f", str(ROOT / "integration/litellm/staging.override.yaml"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["stage", "confirm"])
    args = parser.parse_args()
    scope = json.loads((RUNTIME / "scope.json").read_text())
    if scope.get("project") != "medicalcare-staging" or scope.get("database") != "medicalcare_staging":
        raise RuntimeError("Refusing non-isolated database")
    identity = subprocess.run(COMPOSE + ["ps", "-q", "api"], text=True, capture_output=True, check=True).stdout.strip()
    project = subprocess.run(["docker", "inspect", "--format", '{{index .Config.Labels "com.docker.compose.project"}}',
                              identity], text=True, capture_output=True, check=True).stdout.strip()
    if project != "medicalcare-staging":
        raise RuntimeError("Refusing a non-staging Core container")
    env = dotenv_values(RUNTIME / "runtime.env")
    if args.mode == "stage":
        seeded = subprocess.run(COMPOSE + ["exec", "-T", "api", "node", "-"],
                                input=(ROOT.parent / "medicalcare-core/scripts/staging/seed.cjs").read_text(encoding="utf-8"),
                                text=True, capture_output=True, check=True)
        fixture = json.loads(seeded.stdout.strip().splitlines()[-1])
        pending = {"email": fixture["users"]["patient"]["email"]}
    else:
        pending = json.loads(PENDING.read_text(encoding="utf-8"))
    with httpx.Client(base_url="http://127.0.0.1:3330/api/v1", timeout=75, trust_env=False) as client:
        def post(path, body):
            response = client.post(path, json=body)
            if not response.is_success:
                raise RuntimeError(f"{path}: HTTP {response.status_code}")
            return response.json()["data"]

        login = post("/auth/login", {"email": pending["email"], "password": env["STAGING_FIXTURE_PASSWORD"]})
        client.headers["Authorization"] = "Bearer " + login["accessToken"]
        if args.mode == "stage":
            slots = post("/assistant/run", {"tool": "check_availability", "doctorId": fixture["doctorId"],
                                           "date": fixture["date"]})
            action = {"tool": "book_appointment", "arguments": {
                "doctorId": fixture["doctorId"], "planId": slots["planId"], "date": fixture["date"],
                "timeSlot": slots["availableSlots"][0],
            }}
            result = post("/assistant/agent/chat", {"message": "Chuẩn bị đặt lịch để kiểm tra chuyển đổi cấu trúc", "action": action})
            assert result["status"] == "pending_confirmation"
            pending.update({"conversation_id": result["conversation_id"], "confirmation_id": result["confirmation_id"]})
            PENDING.write_text(json.dumps(pending), encoding="utf-8")
            print("Staged synthetic booking before rebuild; no appointment created and no token persisted.")
        else:
            history = client.get("/assistant/agent/conversations/" + pending["conversation_id"])
            history.raise_for_status()
            responses = history.json()["data"]["responses"]
            assert responses[-1]["status"] == "pending_confirmation"
            body = {"confirmation_id": pending["confirmation_id"], "confirmed": True}
            result = post("/assistant/agent/confirm", body)
            appointment = result["structured_data"]
            appointment_id = appointment.get("id") or appointment.get("_id")
            assert appointment_id and appointment["status"] in {"pending", "confirmed"}
            receipt = post("/assistant/run", {"tool": "get_appointment", "appointmentId": appointment_id})
            assert (receipt.get("id") or receipt.get("_id")) == appointment_id
            assert client.post("/assistant/agent/confirm", json=body).status_code == 409
            report = {"synthetic_only": True, "pending_conversation_survived_rebuild": True,
                      "confirmation_survived_rebuild": True, "core_receipt_verified": True,
                      "replay_denied": True}
            (RUNTIME / "refactor-e2e.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("Passed: pre-refactor pending state -> rebuilt agent -> Core appointment; replay denied.")


if __name__ == "__main__":
    main()
