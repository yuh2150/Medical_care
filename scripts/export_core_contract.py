"""Export AI-side JSON schemas; this does not imply Medical Core implements them."""

from __future__ import annotations

import json
from pathlib import Path

from medical_ai.bookings.core_adapter import (
    CoreCapabilities,
    CoreConfirmationReceipt,
    CoreConfirmationRequest,
    ExplicitConfirmation,
)


def main() -> None:
    output = Path("contracts/medical_core_ai_v1.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    contract = {
        "version": "medical-core-ai-v1",
        "implementation_status": "AI_ADAPTER_ONLY_CORE_DEPENDENCY_UNVERIFIED",
        "base_url": "externally_configured_https_service_origin",
        "endpoints": {
            "GET /internal/ai/v1/capabilities": "CoreCapabilities",
            "POST /internal/ai/v1/booking-confirmations": "CoreConfirmationReceipt",
        },
        "required_request_fields": [
            "contract_version",
            "tenant_id",
            "subject_id",
            "patient_id",
            "proposal_id",
            "expected_revision",
            "slot_id",
            "doctor_id",
            "specialty_id",
            "appointment_date",
            "start_time",
            "proposal_expires_at",
            "confirmation",
            "idempotency_key",
        ],
        "required_headers": [
            "Authorization: exchanged service token",
            "X-Tenant-ID",
            "X-AI-Contract",
            "Idempotency-Key",
        ],
        "token_claims": {
            "purpose": "appointment_booking",
            "scope": "appointments:confirm",
            "max_lifetime_seconds": 300,
            "required": ["issuer", "audience", "tenant_id", "subject_id", "expires_at"],
        },
        "core_requirements": [
            "Independently verify confirmation evidence",
            "Re-authorize patient and tenant",
            "Atomically reserve slot",
            "Durable tenant-scoped idempotency binding key to request payload",
            "Return identical receipt on retry; 409 on key/payload conflict",
            "Never accept frontend JWT forwarding",
        ],
        "schemas": {
            kind.__name__: kind.model_json_schema()
            for kind in (CoreCapabilities, ExplicitConfirmation, CoreConfirmationRequest, CoreConfirmationReceipt)
        },
    }
    output.write_text(json.dumps(contract, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
