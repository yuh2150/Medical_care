from prometheus_client import Counter, Gauge

PENDING_REVIEWS = Gauge(
    "medical_ai_pending_human_reviews",
    "Current number of durable human reviews awaiting a decision",
)
RESUME_FAILURES = Counter(
    "medical_ai_human_review_resume_failures_total",
    "Durable human review resume failures",
    ["reason"],
)
REVIEW_EXPIRY = Counter(
    "medical_ai_human_review_expiry_total",
    "Expired durable human reviews",
)
REVIEW_AUTHORIZATION_DENIAL = Counter(
    "medical_ai_human_review_authorization_denial_total",
    "Denied human review authorization attempts",
)
