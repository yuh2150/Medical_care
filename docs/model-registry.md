# SCIN release status

No SCIN checkpoint is qualified or registered for clinical use. The generic registry interface below remains available; promotion requires independent approval. See [Skin Analysis](../SKIN_ANALYSIS.md).

# MLflow Tracking + Model Registry

Muc tieu: giai thich ro model lifecycle.

## MLflow tracking

Tracking duoc bat trong cac component:

- Data ingestion/validation/transformation
- Training
- Evaluation
- Registry
- Packaging
- Deployment

MLflow log:

- Params: config, dataset, hyperparams, thresholds
- Metrics: accuracy, macro_f1, macro_recall, auc, latency
- Artifacts: metrics.json, quality_gate.json, confusion_matrix.png, calibration.json, registry_result.json, packaged assets

## Artifacts luu o dau

- artifacts/scin/model/* (training outputs)
- artifacts/reports/model_evaluation/* (metrics, quality gate)
- artifacts/reports/model_registry/registry_result.json
- artifacts/packages/model/* (packaged model)

## Registry strategy

Ho tro 2 kieu:

- alias_only: chi gan alias cho model version
- stage_and_alias: gan alias + transition stage

Alias mac dinh:

- champion: model duoc su dung o production
- candidate: model fail gate hoac dang thu nghiem
- shadow: shadow mode (chi theo doi, khong thay the)

## Promote flow

1. Dang ky model (register_model) vao MLflow Registry
2. Set alias theo quality gate
3. (Optional) transition stage khi enable_stage_transition

## Rollback flow

- Chuyen alias champion ve model version cu (set_registered_model_alias).
- Hoac transition stage ve Archived/Production tuy strategy.

## Metadata files

- artifacts/reports/model_registry/registry_result.json
- artifacts/reports/model_evaluation/quality_gate.json
- artifacts/reports/model_evaluation/metrics.json
- artifacts/scin/model/mlflow_run.json
