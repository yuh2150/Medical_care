# Integration utilities

This directory contains local staging and validation tooling. Application source
is maintained directly in the Core, client, and AI source directories.

| Path | Purpose |
| --- | --- |
| `litellm/` | Gateway setup and isolated synthetic demo API runtime; see [README](litellm/README.md) and [staging runbook](litellm/STAGING.md). |
| `rag_staging/` | Ingestion staging, storage, monitoring, controlled batch execution, and consistency checks; see [runbook](rag_staging/README.md). |
| `final_validation/` | Backend runtime probes for documents, skin, LLMs, Knowledge Graph, monitoring, and recovery. |
| `staging_paths.py` | Normalize local paths used by staging startup. |
| `remediation/` | Historical reports and test evidence, plus the read-only `github_ci.py` inspection utility. |

One-time source patchers and the obsolete dated branch/report preparation scripts
were removed after checking references and their resulting canonical source.
Do not regenerate application source from integration templates. Evidence files
are retained as historical results; they do not certify the current runtime.

Browser checks are maintained in the client repo at `scripts/e2e/staging/`;
see the [browser runbook](../../medicalcare-client/scripts/e2e/staging/README.md).
The Core fixture seed is maintained in `medicalcare-core/scripts/staging/seed.cjs`.
