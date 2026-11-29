from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta

import pytest

from medical_ai.bookings.confirmation import BookingConfirmationProtocol
from medical_ai.bookings.domain import AppointmentSlot, BookingProposal, Doctor, InMemoryProposalStore, Specialty
from medical_ai.bookings.synthetic import SyntheticBookingDirectory


class FakeCore:
    def __init__(self) -> None:
        self.calls = 0

    def confirm(self, *, proposal: BookingProposal, idempotency_key: str) -> str:
        self.calls += 1
        return f"appointment-{proposal.slot_id}"


def _fixture():
    slot = AppointmentSlot(
        slot_id="slot-1", doctor_id="doctor-1", appointment_date=date(2030, 1, 2), start_time="09:00",
    )
    directory = SyntheticBookingDirectory(
        specialties=[Specialty(specialty_id="s1", name="General")],
        doctors=[Doctor(doctor_id="doctor-1", display_name="Demo", specialty_id="s1")], slots=[slot],
    )
    store = InMemoryProposalStore()
    proposal = store.create(
        tenant_id="tenant-a", patient_id="patient-1", actor_id="user-1", specialty_id="s1", slot=slot,
    )
    core = FakeCore()
    return slot, store, proposal, core, BookingConfirmationProtocol(store, directory, core)


def test_confirmation_is_explicit_and_idempotent():
    _, _, proposal, core, protocol = _fixture()
    first = protocol.confirm(
        proposal_id=proposal.proposal_id, tenant_id="tenant-a", actor_id="user-1",
        expected_revision=1, idempotency_key="confirm-1",
    )
    second = protocol.confirm(
        proposal_id=proposal.proposal_id, tenant_id="tenant-a", actor_id="user-1",
        expected_revision=1, idempotency_key="confirm-1",
    )
    assert first == second
    assert core.calls == 1


def test_confirmation_rejects_cross_tenant_and_slot_conflict():
    slot, _, proposal, core, protocol = _fixture()
    with pytest.raises(PermissionError, match="proposal_access_denied"):
        protocol.confirm(
            proposal_id=proposal.proposal_id, tenant_id="tenant-b", actor_id="user-1",
            expected_revision=1, idempotency_key="wrong-tenant",
        )
    slot.available = False
    with pytest.raises(RuntimeError, match="slot_conflict"):
        protocol.confirm(
            proposal_id=proposal.proposal_id, tenant_id="tenant-a", actor_id="user-1",
            expected_revision=1, idempotency_key="conflict",
        )
    assert core.calls == 0


def test_expired_proposal_and_concurrent_double_confirmation_are_rejected():
    _, store, proposal, _, protocol = _fixture()
    store._items[proposal.proposal_id] = proposal.model_copy(
        update={"expires_at": datetime.now(UTC) - timedelta(seconds=1)}
    )
    with pytest.raises(RuntimeError, match="proposal_expired"):
        protocol.confirm(
            proposal_id=proposal.proposal_id, tenant_id="tenant-a", actor_id="user-1",
            expected_revision=1, idempotency_key="expired",
        )

    _, _, fresh, core, fresh_protocol = _fixture()
    def confirm(key: str) -> str:
        try:
            return fresh_protocol.confirm(
                proposal_id=fresh.proposal_id, tenant_id="tenant-a", actor_id="user-1",
                expected_revision=1, idempotency_key=key,
            )
        except RuntimeError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(confirm, ["race-a", "race-b"]))
    assert sum(item.startswith("appointment-") for item in results) == 1
    assert any("proposal_state_conflict" in item for item in results)
    assert core.calls == 1
