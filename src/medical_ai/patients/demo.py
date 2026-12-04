from __future__ import annotations

from datetime import UTC, datetime, timedelta

from medical_ai.bookings.domain import AppointmentSlot, Doctor, Specialty
from medical_ai.bookings.synthetic import SyntheticBookingDirectory
from medical_ai.patients.domain import PatientContextProjection, PatientProvenance
from medical_ai.patients.synthetic import SyntheticPatientContextAdapter


def build_demo_patient_adapter() -> SyntheticPatientContextAdapter:
    return SyntheticPatientContextAdapter([PatientContextProjection(
        patient_id="demo-patient-001", tenant_id="default", owner_subject="dev",
        assigned_subjects={"dev-service"}, demographics={"age": 42, "region": "synthetic"},
        medical_history=["synthetic hypertension history"], medications=["synthetic medication A"],
        allergies=["synthetic allergy status unknown"], social_context={"smoking": "not recorded"},
        encounter_summaries=["Synthetic follow-up encounter; no clinical verification."],
        missing_fields=["verified diagnosis", "verified medication reconciliation"],
        provenance=PatientProvenance(
            source="AI-08 isolated demo fixture", source_revision="ai08-demo-v1",
            license="project-test-fixture", synthetic=True,
        ),
    )])


def build_demo_booking_directory() -> SyntheticBookingDirectory:
    appointment_date = datetime.now(UTC).date() + timedelta(days=7)
    return SyntheticBookingDirectory(
        specialties=[Specialty(specialty_id="specialty-general", name="General Medicine")],
        doctors=[Doctor(
            doctor_id="doctor-demo-001", display_name="Demo Clinician",
            specialty_id="specialty-general",
        )],
        slots=[AppointmentSlot(
            slot_id="slot-demo-001", doctor_id="doctor-demo-001",
            appointment_date=appointment_date, start_time="09:00", available=True,
        )],
    )
