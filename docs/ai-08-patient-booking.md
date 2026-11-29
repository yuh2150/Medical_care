# AI-08 Patient Context and Booking Boundary

## Delivered scope

AI-08A is an isolated synthetic demonstration. Medical Core remains the system of record. The AI service has no
patient database and no appointment write tool. LangGraph may read an allowlisted synthetic projection and create
an expiring, non-binding proposal. It cannot confirm an appointment.

The patient access decision requires an exact tenant, an allowlisted purpose, `patient:read`, and either self,
assigned-care-team, or tenant-admin authorization. Booking additionally requires `appointments:read`. Raw free-text
encounter narratives are excluded from summaries. Patient context is appended only after Canonical RAG returns; it
is never inserted into the RAG question or outbound provider prompt.

## Meddies provenance and license gate

- Source: https://huggingface.co/datasets/Meddies/meddies-persona-vie
- Revision: `318ad9e530bfc054b0adf1bb439a8badfe91feb3`
- License: `CC-BY-NC-4.0`
- Classification: synthetic personas, not patient charts and not clinical ground truth.

The importer accepts only an explicitly supplied batch of 50-200 records and maps allowlisted structured fields.
The test suite validates it with 50 generated schema-compatible fixtures. A one-time read-only dataset-server check
also processed 50 source rows in memory: 50 imported, 0 duplicates, 0 missing required structures, schema `1.1.0`,
batch SHA-256 `4be58e6ac3539cb075f1e3da1211aac790199dd2076a2bafc4811d0b2c816005`. No source rows or LLM narrative fields
were copied into this repository. Commercial use requires a separate license review.

## Core confirmation contract required for AI-08B

Medical Core must expose an internal, tenant-bound service contract. The request should contain the opaque proposal
ID, selected slot identifiers, patient reference, expected proposal revision, idempotency key, and explicit user
confirmation evidence. Authentication must use short-lived service-token exchange with issuer, audience, tenant,
purpose, and scopes; the frontend/user JWT must not be forwarded to the AI service or replayed to Core.

Core must re-authorize the patient, re-read the slot, execute its existing atomic reservation/appointment transaction,
and return the same appointment identifier for retries with the same tenant-scoped idempotency key. A conflict,
expired proposal, wrong tenant, wrong subject, or consumed revision must fail closed. The AI response must never be
treated as confirmation.

The current reusable Core implementation is evidenced by:

- `src/modules/appointments/appointments.service.ts`: `AppointmentsService.create()` and transaction handling.
- `src/modules/plans/repositories/plans.repository.ts`: atomic `reserveTimeSlot()`.
- `src/modules/appointments/schemas/appointment.schema.ts`: active-slot unique index.
- `src/modules/appointments/appointments.controller.ts`: authenticated create/ownership boundary.

The existing public contracts are not sufficient for AI-08B because Core and AI token issuer/audience contracts differ,
Core lacks a minimal clinical projection endpoint, and appointment creation has no tenant-scoped idempotency key.

AI-08B remains blocked until Core provides service authentication, a minimal patient projection, tenant enforcement,
and a durable idempotency/confirmation contract. The in-memory confirmation protocol exists solely to test these
semantics; it is not wired to an API or registered as an agent tool.

## Data handling

The synthetic demo adapter is disabled by default and forbidden in staging/production. Proposals are in-memory and
expire after ten minutes. Production deployment additionally requires durable encrypted proposal storage, retention
and cleanup policy, key management, audit events in Core, and an approved data-processing/privacy review.
