# AI-02B durable human review operations

Durable review is disabled by default. Enable it only with a dedicated PostgreSQL database role and after
running the numbered application migrations plus `PostgresSaver.setup()`. The application performs both when
`DATABASE_INIT_ON_STARTUP=true`; production deployments should run the same initialization in a controlled
migration job instead.

Checkpoint state is an allowlist of opaque workflow IDs, SHA-256 digests, an expected revision, and the workflow
phase. It must never contain request text, patient context, document text, credentials, or resume tokens. The
serializer has pickle fallback disabled and does not permit arbitrary JSON modules. Staging and production also
require `HITL_CHECKPOINT_ENCRYPTION_KEY`, a base64-encoded 16, 24, or 32 byte AES key supplied by the deployment
secret manager. Keep previous keys available during a planned drain; complete or cancel old workflows before
rotation because this milestone does not provide multi-key decryption.

`HITL_RETENTION_DAYS` defaults to 30 days and is the approved maximum age for completed, rejected, expired, or
cancelled workflow rows and their LangGraph checkpoints. A deployment cleanup job must delete the matching
LangGraph thread with `PostgresSaver.delete_thread()` before deleting the review row. Append-only review audit
records follow the organization's regulated audit retention policy and are not removed by that cleanup. Until
that cleanup job and key rotation runbook are deployed, real patient workflows must remain disabled.

Resume is never automatic. A reviewer with the `clinician_reviewer` role and `agents:review` scope must present
the opaque single-use token. The service atomically consumes it, rechecks tenant, provider configuration,
document version/governance revision, and then resumes the PHI-free checkpoint. Hard privacy denials do not
create a review.
