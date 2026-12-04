from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from secrets import token_urlsafe
from threading import Lock
from typing import Protocol

from pydantic import BaseModel, Field


class Specialty(BaseModel):
    specialty_id: str
    name: str


class Doctor(BaseModel):
    doctor_id: str
    display_name: str
    specialty_id: str


class AppointmentSlot(BaseModel):
    slot_id: str
    doctor_id: str
    appointment_date: date
    start_time: str
    available: bool = True


class ProposalStatus(StrEnum):
    PROPOSED = "proposed"
    EXPIRED = "expired"
    CONFIRMED = "confirmed"
    CONFLICTED = "conflicted"


class BookingProposal(BaseModel):
    proposal_id: str
    tenant_id: str = Field(exclude=True)
    patient_id: str = Field(exclude=True)
    actor_id: str = Field(exclude=True)
    specialty_id: str
    doctor_id: str
    slot_id: str
    appointment_date: date
    start_time: str
    expires_at: datetime
    revision: int = 1
    status: ProposalStatus = ProposalStatus.PROPOSED
    confirmation_required: bool = True


class BookingDirectoryPort(Protocol):
    def search_specialties(self, query: str) -> list[Specialty]: ...
    def find_doctors(self, specialty_id: str) -> list[Doctor]: ...
    def get_slots(self, doctor_id: str, appointment_date: date) -> list[AppointmentSlot]: ...
    def slot_available(self, slot_id: str) -> bool: ...


class InMemoryProposalStore:
    def __init__(self) -> None:
        self._items: dict[str, BookingProposal] = {}
        self._lock = Lock()

    def create(
        self, *, tenant_id: str, patient_id: str, actor_id: str, specialty_id: str,
        slot: AppointmentSlot, ttl: timedelta = timedelta(minutes=10),
    ) -> BookingProposal:
        proposal = BookingProposal(
            proposal_id=token_urlsafe(24), tenant_id=tenant_id, patient_id=patient_id,
            actor_id=actor_id, specialty_id=specialty_id, doctor_id=slot.doctor_id,
            slot_id=slot.slot_id, appointment_date=slot.appointment_date,
            start_time=slot.start_time, expires_at=datetime.now(UTC) + ttl,
        )
        with self._lock:
            self._items[proposal.proposal_id] = proposal
        return proposal

    def get(self, proposal_id: str) -> BookingProposal | None:
        with self._lock:
            proposal = self._items.get(proposal_id)
            if proposal and proposal.status == ProposalStatus.PROPOSED and proposal.expires_at <= datetime.now(UTC):
                proposal = proposal.model_copy(update={"status": ProposalStatus.EXPIRED, "revision": proposal.revision + 1})
                self._items[proposal_id] = proposal
            return proposal

    def compare_and_set(self, proposal_id: str, expected_revision: int, status: ProposalStatus) -> bool:
        with self._lock:
            current = self._items.get(proposal_id)
            if current is None or current.revision != expected_revision or current.status != ProposalStatus.PROPOSED:
                return False
            self._items[proposal_id] = current.model_copy(update={"status": status, "revision": current.revision + 1})
            return True
