from __future__ import annotations

from datetime import date

from medical_ai.bookings.domain import AppointmentSlot, BookingDirectoryPort, Doctor, Specialty


class SyntheticBookingDirectory(BookingDirectoryPort):
    def __init__(
        self, *, specialties: list[Specialty], doctors: list[Doctor], slots: list[AppointmentSlot],
    ) -> None:
        self.specialties = specialties
        self.doctors = doctors
        self.slots = slots

    def search_specialties(self, query: str) -> list[Specialty]:
        needle = query.casefold().strip()
        return [item for item in self.specialties if needle in item.name.casefold()][:10]

    def find_doctors(self, specialty_id: str) -> list[Doctor]:
        return [item for item in self.doctors if item.specialty_id == specialty_id][:10]

    def get_slots(self, doctor_id: str, appointment_date: date) -> list[AppointmentSlot]:
        return [item for item in self.slots
                if item.doctor_id == doctor_id and item.appointment_date == appointment_date and item.available][:20]

    def slot_available(self, slot_id: str) -> bool:
        return any(item.slot_id == slot_id and item.available for item in self.slots)
