from __future__ import annotations

from datetime import UTC, datetime
from threading import Lock
from typing import Protocol

from medical_ai.bookings.domain import BookingDirectoryPort, BookingProposal, InMemoryProposalStore, ProposalStatus


class CoreBookingPort(Protocol):
    def confirm(self, *, proposal: BookingProposal, idempotency_key: str) -> str: ...


class BookingConfirmationProtocol:
    """Core-bound confirmation protocol; never registered as an agent tool."""

    def __init__(self, store: InMemoryProposalStore, directory: BookingDirectoryPort, core: CoreBookingPort) -> None:
        self._store = store
        self._directory = directory
        self._core = core
        self._lock = Lock()
        self._results: dict[str, str] = {}

    def confirm(
        self, *, proposal_id: str, tenant_id: str, actor_id: str, expected_revision: int,
        idempotency_key: str,
    ) -> str:
        with self._lock:
            proposal = self._store.get(proposal_id)
            if proposal is None or proposal.tenant_id != tenant_id or proposal.actor_id != actor_id:
                raise PermissionError("proposal_access_denied")
            result_key = f"{tenant_id}:{actor_id}:{proposal_id}:{idempotency_key}"
            if result_key in self._results:
                return self._results[result_key]
            if proposal.expires_at <= datetime.now(UTC) or proposal.status == ProposalStatus.EXPIRED:
                raise RuntimeError("proposal_expired")
            if proposal.status != ProposalStatus.PROPOSED or proposal.revision != expected_revision:
                raise RuntimeError("proposal_state_conflict")
            if not self._directory.slot_available(proposal.slot_id):
                self._store.compare_and_set(proposal_id, expected_revision, ProposalStatus.CONFLICTED)
                raise RuntimeError("slot_conflict")
            result = self._core.confirm(proposal=proposal, idempotency_key=idempotency_key)
            if not self._store.compare_and_set(proposal_id, expected_revision, ProposalStatus.CONFIRMED):
                raise RuntimeError("concurrent_confirmation")
            self._results[result_key] = result
            return result
