"""Allowed Core tool arguments; execution uses the authenticated Core gateway."""

HEALTH_FIELDS = {
    "calculate_bmi": {"weightKg", "heightCm", "age"},
    "collect_symptoms": {"symptoms", "patientId"},
    "check_red_flags": {"symptoms", "patientId"},
    "triage_patient": {"symptoms", "patientId"},
    "recommend_health_screening": {"query"},
}
