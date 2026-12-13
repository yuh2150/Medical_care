"""Exercise real Qwen tool calling and booking against synthetic isolated Core fixtures."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".cache/care-staging"
COMPOSE = ["docker", "compose", "--env-file", str(RUNTIME / "runtime.env"),
           "--env-file", str(ROOT / ".cache/litellm-staging/compose.env"),
           "--env-file", str(RUNTIME / "chat.env"),
           "-f", str(ROOT / "ai-agent/staging/compose.yml"),
           "-f", str(ROOT / "integration/litellm/staging.override.yaml")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--turn-delay", type=float, default=12,
                        help="Human-paced turns for the configured 7000 token/minute Qwen route")
    args = parser.parse_args()
    scope = json.loads((RUNTIME / "scope.json").read_text())
    if scope.get("database") != "medicalcare_staging" or scope.get("project") != "medicalcare-staging":
        raise RuntimeError("Refusing non-isolated database")
    seeded = subprocess.run(COMPOSE + ["exec", "-T", "api", "node", "-"],
                            input=(ROOT.parent / "medicalcare-core/scripts/staging/seed.cjs").read_text(encoding="utf-8"),
                            text=True, capture_output=True, check=True)
    fixture = json.loads(seeded.stdout.strip().splitlines()[-1])
    env = dotenv_values(RUNTIME / "runtime.env")
    report = {"model": "groq/qwen/qwen3.8-27b", "synthetic_only": True,
              "turn_delay_seconds": args.turn_delay, "turns": []}
    with httpx.Client(base_url="http://127.0.0.1:3330/api/v1", timeout=75, trust_env=False) as client:
        def post(path, body):
            response = client.post(path, json=body)
            if not response.is_success:
                raise RuntimeError(f"{path}: HTTP {response.status_code}")
            return response.json()["data"]

        login = post("/auth/login", {"email": fixture["users"]["patient"]["email"],
                                    "password": env["STAGING_FIXTURE_PASSWORD"]})
        client.headers["Authorization"] = "Bearer " + login["accessToken"]
        conversation = None

        def chat(message):
            nonlocal conversation
            if report["turns"]:
                time.sleep(max(0, args.turn_delay))
            result = post("/assistant/agent/chat", {"message": message,
                          **({"conversation_id": conversation} if conversation else {})})
            conversation = result["conversation_id"]
            report["turns"].append({"user": message, "status": result["status"],
                                    "intent": result["intent"], "message": result["message"]})
            print(json.dumps(report["turns"][-1], ensure_ascii=False), flush=True)
            return result

        result = chat(f"Tôi muốn tìm bác sĩ {fixture['doctorName']} để khám ngày {fixture['date']} buổi sáng. "
                      "Tôi chỉ khám định kỳ, không có triệu chứng. Hãy tìm bác sĩ và kiểm tra lịch trống giúp tôi.")
        assert not result["requires_confirmation"], "Model must ask the user to choose a slot"
        result = chat("Tôi chọn bác sĩ vừa tìm được, khung 09:00-10:00 ngày đã nói. Hãy chuẩn bị đặt lịch đó.")
        # A model may ask one more clarification; supply the complete explicit selection again.
        if not result["requires_confirmation"]:
            result = chat(f"Tôi chọn {fixture['doctorName']}, ngày {fixture['date']}, giờ 09:00-10:00. "
                          "Hãy kiểm tra lịch trống và chuẩn bị yêu cầu đặt lịch để tôi bấm xác nhận.")
        assert result["requires_confirmation"], "Expected a server-staged booking"
        action = result["structured_data"]["action"]
        assert action["arguments"]["doctorId"] == fixture["doctorId"]
        assert action["arguments"]["planId"] == fixture["planId"]
        assert action["arguments"]["timeSlot"] == "09:00-10:00"
        receipt = post("/assistant/agent/confirm", {"confirmation_id": result["confirmation_id"], "confirmed": True})
        appointment = receipt["structured_data"]
        identity = appointment.get("id") or appointment.get("_id")
        assert identity and appointment["status"] in {"pending", "confirmed"}
        current = post("/assistant/run", {"tool": "get_appointment", "appointmentId": identity})
        assert (current.get("id") or current.get("_id")) == identity
        replay = client.post("/assistant/agent/confirm", json={"confirmation_id": result["confirmation_id"], "confirmed": True})
        assert replay.status_code == 409
        status = chat(f"Kiểm tra trạng thái lịch hẹn {identity} giúp tôi.")
        assert status["intent"] == "get_appointment"
        assert status["structured_data"].get("status") in {"pending", "confirmed"}
        report.update({"booking_confirmed_by_core": True, "status_verified": True, "replay_denied": True})
        (RUNTIME / "chat-e2e.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Passed: real Qwen chat -> tool calls -> confirmation -> Core appointment -> status; replay denied.")


if __name__ == "__main__":
    main()
