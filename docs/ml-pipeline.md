# ML Pipeline

Muc tieu: nhin vao la hieu training/evaluation.

## Stage overview

| Stage | Script | Input | Output | Artifacts |
| --- | --- | --- | --- | --- |
| 01 Data Ingestion | src/pipelines/stage_01_data_ingestion.py | Kaggle dataset | Zip + extract | artifacts/data_ingestion/ingestion_status.json, raw data |
| 02 Data Validation | src/pipelines/stage_02_data_validation.py | metadata CSV + images | Validation report | artifacts/data_validation/validation_report.json |
| 03 Data Transformation | src/pipelines/stage_03_data_transformation.py | validated metadata + images | split train/val/test | artifacts/data_transformation/{train,val,test}/manifest.csv, transforms_config.json |
| 03 Model Trainer | src/pipelines/stage_03_model_trainer.py | transformed splits | trained ViT | artifacts/experiments/vit_ham10000/model_best.pt, model_last.pt, metrics.json, training_history.json |
| 04 Model Evaluation | src/pipelines/stage_04_model_evaluation.py | model checkpoint + test split | metrics + quality gate | artifacts/reports/model_evaluation/metrics.json, quality_gate.json, confusion_matrix.png, calibration.json, latency.json, predictions.csv |
| 05 Model Registry | src/pipelines/stage_05_model_registry.py | trainer run info + quality gate | registry update | artifacts/reports/model_registry/registry_result.json |
| 06 Model Packaging | src/pipelines/stage_06_model_packaging.py | model checkpoint + transforms | packaged assets | artifacts/packages/model/{weights.pt, transforms_config.json, model.ts.pt, mlflow_model} |
| 07 Model Deployment | src/pipelines/stage_07_model_deployment.py | model alias/version | deploy manifest | deployments/*/deployment_manifest.json, fastapi.env or kserve_inferenceservice.json |
| 08 Batch Prediction | src/pipelines/stage_08_batch_prediction.py | images in input dir | predictions CSV | artifacts/predictions/batch/predictions.csv |
| 09 Schema Enforcement | src/pipelines/stage_09_schema_enforcement.py | metadata CSV | schema report | artifacts/data_validation/schema_enforcement_report.json |
| 10 Data Drift | src/pipelines/stage_10_data_drift.py | train/test manifests | drift report | artifacts/drift/drift_report.json, drift_report.html |
| 11 Data Lineage | src/pipelines/stage_11_data_lineage.py | config only | lineage graph | artifacts/lineage/lineage.json, lineage.md |

## Input/Output chi tiet

- Ingestion: tai ZIP tu Kaggle, giai nen vao artifacts/data_ingestion/raw.
- Validation: check schema, labels, images, split leakage -> validation_report.json.
- Transformation: tao split (train/val/test) + manifests + transforms_config.json.
- Training: dung ViTForImageClassification, ghi checkpoint/metrics, co MLflow run.
- Evaluation: tinh accuracy, macro_f1, macro_recall, auc, calibration, latency, fairness; tao quality_gate.json.
- Registry: dang ky model tu trainer run (runs:/<run_id>/model) vao MLflow Registry, gan alias.
- Packaging: export TorchScript/MLflow pyfunc (tuy config).
- Deployment: tao fastapi.env hoac KServe manifest.
- Batch prediction: predict cho folder anh, tao predictions.csv + drift report (psi).

## Quality gate

Quality gate duoc tinh trong Model Evaluation:

- min_accuracy >= 0.55
- min_macro_f1 >= 0.40
- min_macro_recall >= 0.55
- min_auc >= 0.75
- max_ece <= 0.30
- max_latency_ms (p95) <= 120.0
- max_allowed_regression <= 0.02 (neu so sanh voi production_model_path)

Neu quality gate fail:

- ModelEvaluation se raise RuntimeError.
- ModelRegistry se dung lai neu fail_on_gate=true (mac dinh).

## Registry flow

1. Training log model vao MLflow (trainer_run_id + logged_model_artifact_path).
2. Registry doc metrics + quality_gate.json.
3. Dang ky model va tao model_version.
4. Gan alias:
   - pass -> champion
   - fail -> candidate
   - shadow_mode -> shadow
5. (Optional) transition stage neu registry_strategy=stage_and_alias hoac enable_stage_transition.

## Khi nao pipeline fail

- Ingestion: khong tai duoc dataset, file zip missing, structure invalid.
- Validation: metadata/file anh missing hoac is_valid=false.
- Transformation: khong tim thay anh/manifest.
- Training/Evaluation: checkpoint missing, GPU/torch errors.
- Evaluation: quality gate fail.
- Registry: MLflow unavailable, trainer_run_id missing, fail_on_gate=true.
