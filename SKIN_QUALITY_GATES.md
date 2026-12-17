# Skin research quality gates — version2

On2026-12-14 the user requested lowering the accuracy threshold to70%. This is a
protocol change after the existing validation results were observed, not a new training
result or an independent improvement. `configs/skin_acceptance.json` is canonical;
the pipeline YAML mirrors it. The shared evaluation entry points consume these limits.

| Check | Version1 | Version2 |
|---|---:|---:|
| Minimum Accuracy | 0.75 | 0.70 |
| Minimum Macro F1 | 0.65 | 0.65 |
| Minimum Macro Recall | 0.65 | 0.65 |
| Minimum AUC | 0.75 | 0.75 |
| Maximum ECE | 0.08 | 0.08 |
| Maximum p95 latency | 122ms | 122ms |

The existing checkpoint's frozen validation accuracy remains74.5088%, MacroF171.4395%,
balanced accuracy71.5379%, AUC95.6218%, ECE3.2990%. Rechecking the existing receipt against
version2 makes only the accuracy check newly pass. Request latency remains unavailable,
so the composite gate still FAILS. Synthetic model-only timing does not replace it.

Old `val-evaluation.json`, `quality_gate.json` and audit reports remain immutable version1
evidence. A separate `artifacts/skin22/acceptance-v2-reassessment.json` records both protocol
hashes, source receipt hash, frozen model hash and the new decision. No TEST inference,
retraining, calibration change or threshold tuning on TEST was performed.

OOD, independent clinical review, authorization, clinician review and abstention holds are
unchanged. Even all numeric checks passing cannot authorize clinical release. This update
does not mark Knowledge Base/RAG/GraphRAG, product integration or model qualification done.
