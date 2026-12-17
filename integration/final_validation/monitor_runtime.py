"""Query real observation backends without persisting trace/log content."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


def main():
    result = {"tested_at": datetime.now(UTC).isoformat(), "content_recorded": False}
    with httpx.Client(timeout=15, trust_env=False) as client:
        response = client.get(
            "http://127.0.0.1:19090/api/v1/query",
            params={"query": 'medicalcare_litellm_demo_requests_total{status="answered"}'},
        )
        response.raise_for_status()
        rows = response.json()["data"]["result"]
        result["synthetic_answer_counter"] = sum(float(row["value"][1]) for row in rows)
        for job in ["rag-api", "airflow-task"]:
            response = client.get(
                "http://127.0.0.1:13100/loki/api/v1/query_range",
                params={
                    "query": '{job="' + job + '"}',
                    "limit": 5,
                    "start": str(int((time.time() - 7200) * 1e9)),
                    "end": str(int(time.time() * 1e9)),
                },
            )
            response.raise_for_status()
            result[job + "_recent_log_entries"] = sum(len(row["values"]) for row in response.json()["data"]["result"])
        response = client.get(
            "http://127.0.0.1:13200/api/search", params={"tags": "service.name=rag-staging-api", "limit": 10}
        )
        response.raise_for_status()
        result["rag_recent_traces"] = len(response.json().get("traces", []))
        env = dotenv_values(ROOT / ".cache/rag-staging/runtime.env")
        response = client.get(
            "http://127.0.0.1:13301/api/dashboards/uid/rag-airflow-staging",
            auth=("staging-admin", env["GRAFANA_PASSWORD"]),
        )
        response.raise_for_status()
        result["grafana_dashboard_panels"] = len(response.json()["dashboard"]["panels"])
    result["status"] = (
        "PASS"
        if result["synthetic_answer_counter"] > 0
        and result["rag-api_recent_log_entries"] > 0
        and result["rag_recent_traces"] > 0
        and result["grafana_dashboard_panels"] == 7
        else "PARTIAL"
    )
    result["scope"] = "staging telemetry, not alert delivery or HA acceptance"
    output = ROOT / ".cache/final-integration/monitoring.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
