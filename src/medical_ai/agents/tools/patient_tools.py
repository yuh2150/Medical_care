"""Allowed Core tool arguments; execution uses the authenticated Core gateway."""

PATIENT_FIELDS = {
    "get_vital_signs": {"patientId"},
    "get_medical_history": {"patientId"},
    "check_allergies": {"patientId"},
}
