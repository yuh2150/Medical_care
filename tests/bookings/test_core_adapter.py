from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from medical_ai.bookings.core_adapter import (
    CoreDependencyError,
    ExplicitConfirmation,
    MedicalCoreBookingAdapter,
    ServiceCredential,
)
from medical_ai.bookings.domain import BookingProposal


class Tokens:
    def __init__(self):
        self.calls = 0
        self.token = ServiceCredential(
            "service-only-test-token",
            "core-issuer",
            "core-ai",
            "tenant-a",
            "subject-a",
            "appointment_booking",
            frozenset({"appointments:confirm"}),
            datetime.now(UTC) + timedelta(minutes=2),
        )

    def exchange(self, **kwargs):
        self.calls += 1
        return self.token


def inputs():
    expiry = datetime.now(UTC) + timedelta(minutes=3)
    proposal = BookingProposal(
        proposal_id="opaque-proposal",
        tenant_id="tenant-a",
        patient_id="opaque-patient",
        actor_id="subject-a",
        specialty_id="dermatology",
        doctor_id="doctor-a",
        slot_id="slot-a",
        appointment_date=datetime.now(UTC).date() + timedelta(days=1),
        start_time="09:00",
        expires_at=expiry,
    )
    confirmation = ExplicitConfirmation(
        evidence_id="opaque-user-click-0001",
        subject_id="subject-a",
        proposal_id=proposal.proposal_id,
        proposal_revision=1,
        slot_id="slot-a",
        confirmed_at=datetime.now(UTC),
        expires_at=expiry,
    )
    return {
        "proposal": proposal,
        "tenant_id": "tenant-a",
        "subject_id": "subject-a",
        "expected_revision": 1,
        "idempotency_key": "opaque-idempotency-0001",
        "confirmation": confirmation,
    }


def setup_adapter(*, mode="ok", credential_change=None):
    tokens, requests = Tokens(), []
    if credential_change:
        tokens.token = replace(tokens.token, **credential_change)

    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer service-only-test-token"
        if request.url.path.endswith("capabilities"):
            return httpx.Response(
                200,
                json={
                    "contract_version": "medical-core-ai-v1",
                    "durable_idempotency": mode != "missing_dependency",
                    "atomic_slot_reservation": True,
                    "tenant_bound_service_tokens": True,
                    "minimal_patient_projection": False,
                },
            )
        if mode == "timeout":
            raise httpx.ReadTimeout("test timeout")
        if mode == "conflict":
            return httpx.Response(409)
        if mode == "redirect":
            return httpx.Response(307, headers={"Location": "https://untrusted.example.test"})
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "contract_version": "medical-core-ai-v1",
                "tenant_id": "wrong-tenant" if mode == "mismatch" else body["tenant_id"],
                "subject_id": body["subject_id"],
                "patient_id": "wrong-patient" if mode == "patient_mismatch" else body["patient_id"],
                "proposal_id": body["proposal_id"],
                "proposal_revision": body["expected_revision"],
                "slot_id": body["slot_id"],
                "idempotency_key": request.headers["Idempotency-Key"],
                "appointment_id": "core-appointment",
                "status": "confirmed",
            },
        )

    adapter = MedicalCoreBookingAdapter(
        base_url="https://core.example.test",
        issuer="core-issuer",
        audience="core-ai",
        tokens=tokens,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return adapter, tokens, requests


def test_explicit_confirmation_contract_preserves_replay_identity():
    adapter, tokens, requests = setup_adapter()
    args = inputs()
    first = adapter.confirm(**args)
    second = adapter.confirm(**args)
    assert first == second
    posts = [request for request in requests if request.method == "POST"]
    assert posts[0].content == posts[1].content
    assert b"opaque-user-click-0001" in posts[0].content
    assert tokens.calls == 2


@pytest.mark.parametrize("change", [{"tenant_id": "other"}, {"subject_id": "other"}, {"expected_revision": 2}])
def test_wrong_principal_or_revision_never_reaches_core(change):
    adapter, tokens, requests = setup_adapter()
    args = inputs()
    args.update(change)
    with pytest.raises(PermissionError):
        adapter.confirm(**args)
    assert tokens.calls == 0 and requests == []


@pytest.mark.parametrize(
    "change",
    [
        {"tenant_id": "other"},
        {"audience": "frontend"},
        {"scopes": frozenset()},
        {"expires_at": datetime.now(UTC) - timedelta(minutes=1)},
    ],
)
def test_invalid_service_credentials_cannot_authorize_booking(change):
    adapter, _, requests = setup_adapter(credential_change=change)
    with pytest.raises(PermissionError):
        adapter.confirm(**inputs())
    assert requests == []


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("timeout", "outcome_unknown"),
        ("conflict", "conflict"),
        ("redirect", "unavailable"),
        ("mismatch", "mismatch"),
        ("patient_mismatch", "mismatch"),
        ("missing_dependency", "dependencies_missing"),
    ],
)
def test_core_failure_never_fabricates_confirmation(mode, reason):
    adapter, _, requests = setup_adapter(mode=mode)
    with pytest.raises(CoreDependencyError, match=reason):
        adapter.confirm(**inputs())
    if mode == "missing_dependency":
        assert len(requests) == 1


def test_confirmation_evidence_must_bind_to_the_exact_selected_slot():
    adapter, tokens, _ = setup_adapter()
    args = inputs()
    args["confirmation"] = args["confirmation"].model_copy(update={"slot_id": "different"})
    with pytest.raises(PermissionError, match="explicit_confirmation"):
        adapter.confirm(**args)
    assert tokens.calls == 0
