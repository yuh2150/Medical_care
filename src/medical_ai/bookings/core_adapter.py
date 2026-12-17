"""AI-side Medical Core confirmation contract. Not registered as an agent tool.

The remote Core must implement its own authorization, durable idempotency and
atomic reservation. Local contract tests do not establish that dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Literal, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from medical_ai.bookings.domain import BookingProposal, ProposalStatus

VERSION = "medical-core-ai-v1"


class CoreDependencyError(RuntimeError):
    """Safe typed dependency error; never include credentials or patient payloads."""


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CoreCapabilities(ContractModel):
    contract_version: Literal["medical-core-ai-v1"]
    durable_idempotency: bool
    atomic_slot_reservation: bool
    tenant_bound_service_tokens: bool
    minimal_patient_projection: bool


class ExplicitConfirmation(ContractModel):
    evidence_id: str = Field(min_length=16, max_length=128)
    subject_id: str = Field(min_length=1, max_length=128)
    proposal_id: str = Field(min_length=1, max_length=128)
    proposal_revision: int = Field(ge=1)
    slot_id: str = Field(min_length=1, max_length=128)
    confirmed_at: datetime
    expires_at: datetime


class CoreConfirmationReceipt(ContractModel):
    contract_version: Literal["medical-core-ai-v1"]
    tenant_id: str
    subject_id: str
    patient_id: str
    proposal_id: str
    proposal_revision: int
    slot_id: str
    idempotency_key: str
    appointment_id: str = Field(min_length=1, max_length=128)
    status: Literal["confirmed"]


class CoreConfirmationRequest(ContractModel):
    contract_version: Literal["medical-core-ai-v1"]
    tenant_id: str = Field(min_length=1, max_length=64)
    subject_id: str = Field(min_length=1, max_length=128)
    patient_id: str = Field(min_length=1, max_length=128)
    proposal_id: str = Field(min_length=1, max_length=128)
    expected_revision: int = Field(ge=1)
    slot_id: str = Field(min_length=1, max_length=128)
    doctor_id: str = Field(min_length=1, max_length=128)
    specialty_id: str = Field(min_length=1, max_length=128)
    appointment_date: date
    start_time: str = Field(pattern=r"^\d{2}:\d{2}$")
    proposal_expires_at: datetime
    confirmation: ExplicitConfirmation
    idempotency_key: str = Field(min_length=16, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class ServiceCredential:
    bearer: str = field(repr=False)
    issuer: str
    audience: str
    tenant_id: str
    subject_id: str
    purpose: str
    scopes: frozenset[str]
    expires_at: datetime


class ServiceTokenExchangePort(Protocol):
    """Only service-token exchange implementations; never accept a frontend JWT."""

    def exchange(
        self, *, tenant_id: str, subject_id: str, audience: str, purpose: str, scopes: frozenset[str]
    ) -> ServiceCredential: ...


class MedicalCoreBookingAdapter:
    def __init__(
        self,
        *,
        base_url: str,
        issuer: str,
        audience: str,
        tokens: ServiceTokenExchangePort,
        client: httpx.Client | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Medical Core requires a configured HTTPS service origin")
        if not issuer or not audience:
            raise ValueError("Explicit Core token issuer/audience required")
        self._base = base_url.rstrip("/")
        self._issuer, self._audience, self._tokens = issuer, audience, tokens
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=httpx.Timeout(10, connect=3), follow_redirects=False)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self, *, tenant_id: str, subject_id: str) -> dict[str, str]:
        scopes = frozenset({"appointments:confirm"})
        token = self._tokens.exchange(
            tenant_id=tenant_id,
            subject_id=subject_id,
            audience=self._audience,
            purpose="appointment_booking",
            scopes=scopes,
        )
        now = datetime.now(UTC)
        if (
            not token.bearer
            or "\r" in token.bearer
            or "\n" in token.bearer
            or token.issuer != self._issuer
            or token.audience != self._audience
            or token.tenant_id != tenant_id
            or token.subject_id != subject_id
            or token.purpose != "appointment_booking"
            or not scopes.issubset(token.scopes)
            or token.expires_at.tzinfo is None
            or token.expires_at <= now
            or (token.expires_at - now).total_seconds() > 300
        ):
            raise PermissionError("core_service_token_denied")
        return {"Authorization": "Bearer " + token.bearer, "X-Tenant-ID": tenant_id, "X-AI-Contract": VERSION}

    def confirm(
        self,
        *,
        proposal: BookingProposal,
        tenant_id: str,
        subject_id: str,
        expected_revision: int,
        idempotency_key: str,
        confirmation: ExplicitConfirmation,
    ) -> CoreConfirmationReceipt:
        now = datetime.now(UTC)
        if (
            not tenant_id
            or not subject_id
            or proposal.tenant_id != tenant_id
            or proposal.actor_id != subject_id
            or proposal.status != ProposalStatus.PROPOSED
            or proposal.revision != expected_revision
            or proposal.expires_at.tzinfo is None
            or proposal.expires_at <= now
        ):
            raise PermissionError("proposal_access_or_state_denied")
        if (
            confirmation.subject_id != subject_id
            or confirmation.proposal_id != proposal.proposal_id
            or confirmation.proposal_revision != expected_revision
            or confirmation.slot_id != proposal.slot_id
            or confirmation.confirmed_at.tzinfo is None
            or confirmation.expires_at.tzinfo is None
            or confirmation.confirmed_at > now
            or confirmation.expires_at <= now
            or confirmation.expires_at > proposal.expires_at
            or (now - confirmation.confirmed_at).total_seconds() > 300
        ):
            raise PermissionError("explicit_confirmation_denied")
        if not 16 <= len(idempotency_key) <= 128 or not all(c.isalnum() or c in "-_" for c in idempotency_key):
            raise ValueError("Bounded opaque idempotency key required")
        headers = self._headers(tenant_id=tenant_id, subject_id=subject_id)
        try:
            response = self._client.get(
                self._base + "/internal/ai/v1/capabilities", headers=headers, follow_redirects=False
            )
            response.raise_for_status()
            capabilities = CoreCapabilities.model_validate(response.json())
            if not (
                capabilities.durable_idempotency
                and capabilities.atomic_slot_reservation
                and capabilities.tenant_bound_service_tokens
            ):
                raise CoreDependencyError("core_confirmation_dependencies_missing")
            payload = CoreConfirmationRequest(
                contract_version=VERSION,
                tenant_id=tenant_id,
                subject_id=subject_id,
                patient_id=proposal.patient_id,
                proposal_id=proposal.proposal_id,
                expected_revision=expected_revision,
                slot_id=proposal.slot_id,
                doctor_id=proposal.doctor_id,
                specialty_id=proposal.specialty_id,
                appointment_date=proposal.appointment_date,
                start_time=proposal.start_time,
                proposal_expires_at=proposal.expires_at,
                confirmation=confirmation,
                idempotency_key=idempotency_key,
            ).model_dump(mode="json")
            # The same key and payload may be replayed by the authorized caller. Never
            # invent a confirmation after an ambiguous timeout or silently choose a slot.
            response = self._client.post(
                self._base + "/internal/ai/v1/booking-confirmations",
                json=payload,
                headers={**headers, "Idempotency-Key": idempotency_key},
                follow_redirects=False,
            )
            if response.status_code == 409:
                raise CoreDependencyError("core_slot_or_revision_conflict")
            response.raise_for_status()
            receipt = CoreConfirmationReceipt.model_validate(response.json())
        except httpx.TimeoutException:
            raise CoreDependencyError("core_confirmation_outcome_unknown_retry_same_key") from None
        except (httpx.HTTPError, ValueError):
            raise CoreDependencyError("core_contract_or_transport_unavailable") from None
        expected = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "patient_id": proposal.patient_id,
            "proposal_id": proposal.proposal_id,
            "proposal_revision": expected_revision,
            "slot_id": proposal.slot_id,
            "idempotency_key": idempotency_key,
        }
        if any(getattr(receipt, key) != value for key, value in expected.items()):
            raise CoreDependencyError("core_confirmation_receipt_mismatch")
        return receipt
