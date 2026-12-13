"""Allowed Core tool arguments; execution uses the authenticated Core gateway."""

BOOKING_FIELDS = {
    "search_doctors": {"specialtyId", "query"},
    "search_facilities": {"specialtyId", "query"},
    "check_availability": {"date", "doctorId"},
    "recommend_specialty": {"symptoms", "query"},
    "book_appointment": {"date", "doctorId", "patientId", "planId", "reason", "timeSlot"},
    "reschedule_appointment": {"appointmentId", "date", "doctorId", "planId", "timeSlot"},
    "cancel_appointment": {"reason", "appointmentId"},
    "get_appointment": {"appointmentId"},
    "check_payment_status": {"patientId", "orderId"},
}
