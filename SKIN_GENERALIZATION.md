# Skin22 generalization: env_cv, diagnostics and controlled experiments

Updated 2026-12-13. No full medical-data training was launched in this continuation.
Dataset/version, frozen splits,22-class taxonomy, EfficientNet-B0,224px inference/API
contract and release thresholds are unchanged. No frontend work or model release.

## Environment and execution scope

`C:/Users/Admin/anaconda3/envs/env_cv/python.exe`: Python3.12.13,
Torch2.8.0+cu128, torchvision0.23.0+cu128, timm1.0.32, ONNX Runtime1.19.2,
MLflow3.16.1; RTX5060Ti16GB. Missing MLflow, test, auth/upload and API-import
dependencies were installed. Torch was retained. Dependencies were aligned with the
project where needed; the base environment's newer LangChain remains separate.

Project-compatible LangChain/LangGraph are in `.cache/env-cv-project-deps`, loaded by
`scripts/skin-env-cv.ps1` only for that process. This avoids mixing the older `.venv`
site-packages into env_cv or replacing the user's newer LangChain API globally.
The wrapper restores environment variables after execution and starts no trainer by itself.
If recreating the overlay, use a fresh target directory with env_cv Python:

```powershell
python -m pip install --target .cache/env-cv-project-deps --no-deps langchain-core==0.3.86 langgraph==0.6.11 langgraph-prebuilt==0.6.5 langgraph-checkpoint==3.0.1 langgraph-sdk==0.2.15 langchain==0.3.27 langchain-text-splitters==0.3.11
```

`langgraph-checkpoint-postgres==3.0.5` is installed for the project API import contract.
Dependency freeze/install/test evidence is in `.cache/skin22-final/env-cv-*`.
The pre-existing torchaudio2.7.1/Torch2.8 mismatch remains outside this image module;
do not report the entire conda environment's `pip check` as clean. Torchaudio is unused here.

The previous full run used Torch2.14.1+cu130. Do not resume its checkpoint across runtimes;
the existing resume guard intentionally rejects this. Run a fresh env_cv baseline before
attributing a result difference to one hyperparameter. Reproduction across GPU/runtime
versions is not bitwise guaranteed.

## Changes implemented

- Existing trainer supports a fine-tune-only classifier LR, keeping head-stage LR separate.
- Head stage retains cosine; fine-tuning can use cosine or ReduceLROnPlateau on validation
  MacroF1. Scheduler state/patience and optimizer/RNG state remain resumable.
- Configurable training rotation and ColorJitter strength; inference/VAL/CAL transforms
  remain the same deterministic, EXIF-corrected RGB/ImageNet224 transform.
- Configurable classifier dropout, existing weight decay/label smoothing and a class-weight
  exponent (1=inverse counts,0.5=sqrt,0=uniform). No extra oversampling added.
- Original defaults and weight layout are retained. Non224 input is explicitly refused;
  a future resolution experiment must version train/export/runtime preprocessing together.
- New CLI commands: `plan-experiments`, `diagnose`, `benchmark-runtime`; existing CLI,
  MLflow, model loader, calibration, training curves and guards are reused.

## Error analysis on frozen validation

`artifacts/skin22/generalization-audit-v1/diagnostics.json`:1,934VAL images, no TEST inference,
model SHA57658b471b5eb2469b34300562642cdd9c63d18ea1a70178e55564b1e6ffc9b8.
Accuracy74.5088%, MacroF1 71.4395%, balanced accuracy71.5379%, AUC95.6218%, ECE3.2990%,
Brier0.370070. Previous frozen validation diagnostics give MacroAP76.0479%.
New diagnostics code also computes MacroAP/per-class AP on subsequent runs.

TRAIN accuracy is~99.97% versus VAL74.51%; this supports a generalization concern.
It does not identify one causal hyperparameter. Weighted/smoothed training loss and plain
validation CE differ in definition; absolute train-vs-val losses are not directly comparable.
The head-to-fine-tune LR reset coincides with a transient accuracy drop, motivating a lower
fine-tune head LR ablation; it does not prove that LR is the cause of final errors.

Confidence>90%:804 predictions,34 errors (4.23%); >98%:255 predictions,6 errors (2.35%).
Keep these denominators explicit. Low global ECE does not guarantee individual safety.
Temperature scaling cannot change top1 ranking. Existing risk-coverage on validation:
coverage~90%/risk20.23%;~80%/15.90%;50%/5.17%. These are descriptive ranks, not approved
abstention thresholds. Research inference continues to abstain/recommend human review.

Six high-confidence errors, one per source class, received Grad-CAM and top20%-pixel deletion
versus three seeded random deletions. Five of six had a greater random-deletion confidence
drop. This proxy is inconclusive for attribution faithfulness: scattered mean-filled pixels
can be out-of-distribution. It must not be labeled a clinical localization/faithfulness PASS.
Six reviewed images contain a visible source watermark; some broad CAM overlaps it.
That is a potential shortcut to investigate, not proof of watermark causality or image rights.
Source-label diagnoses and lesion masks were not independently reviewed. Do not automatically
relabel/exclude images based on model disagreement or erase watermarks to hide provenance.

Prior source audit:15,444original→14,281retained;1,163 excluded, no measured cross-split
byte/pixel/near/group overlap. That does not rule out all perceptual duplicates or patient
leakage. TRAIN has211 Sun_Sunlight_Damage images versus1,179 Unknown_Normal; inverse-count
weighting helps rare classes but may amplify ambiguous labels. Class weighting is therefore
an ablation, not assumed optimal. Source patient/site/camera annotations and physician label
provenance are absent; domain shift/label noise remain hypotheses, not measured causes.

## Controlled comparison plan

`artifacts/skin22/ablation-plan-v1/plan.json` and individual YAMLs are already generated.
Each candidate changes exactly one declared field. No candidate or combination has yet
demonstrated improvement. Every research run needs its own matching smoke/review receipt.

| Candidate | Single change | Medical training result |
|---|---|---|
| Historical reference | 5head+45fine, batch64, default config on old runtime | VAL74.51% accuracy /71.44% MacroF1 |
| baseline | Same config, fresh env_cv run | NOT RUN |
| lower-head-lr | Fine-tune head LR1e-4 instead of1e-3 | NOT RUN; first candidate |
| rotation10 | Rotation10degrees instead of15 | NOT RUN |
| no-color-jitter | Jitter strength0 instead of1 | NOT RUN |
| plateau | Fine-tune scheduler Plateau, factor0.5/patience3/minLR1e-6 | NOT RUN |
| weight-decay | AdamW decay0.05 instead of0.01 | NOT RUN |
| dropout | Head dropout0.5 instead of0.3 | NOT RUN |
| label-smoothing | Smoothing0.1 instead of0.05 | NOT RUN |
| sqrt-class-weights | Inverse group-count power0.5 instead of1 | NOT RUN |

Run baseline then lower-head-lr first. Only proceed to remaining candidates within a
predeclared budget; do not launch the whole grid automatically. Compare MacroF1, balanced
accuracy, SkinCancer/Lupus/Vasculitis recall, calibration and confidence-error counts;
no accuracy-only winner. Do not invent a critical-class recall acceptance threshold after
seeing results. Combine only observed beneficial changes in a separately reviewed config.
Confirm baseline and finalist using seeds42,7,123 if affordable, reporting mean/std and
per-class variation. A seed/config change needs a new hash-bound receipt. No resolution
change is justified yet; defer it until cheaper experiments have actual results.

## Run commands for the user (PowerShell)

The environment is prepared on this machine. Run from project root:

```powershell
cd D:\Project\MedicalCare\medicalcare-ai
conda activate env_cv
.\scripts\skin-env-cv.ps1 --help
```

Research training must use verified usage rights and a reviewed experiment, per the user's
latest requirement. Current evidence establishes publisher-declared KaggleCC0, not independent
rights to each source image/physician annotation. No new approval was invented. Templates
are intentionally `approved:false`; do not simply flip booleans or reuse the old baseline
approval for a changed config. Review actual rights, frozen source audit and matching smoke;
retain reviewer/date and evidence hashes. The user-requested full run was not started.

After those prerequisites permit a bounded medical smoke, validate the exact candidate:

```powershell
.\scripts\skin-env-cv.ps1 --config artifacts/skin22/ablation-plan-v1/lower-head-lr.yaml train --dataset artifacts/skin22/prepared-v1 --output artifacts/skin22/lower-head-lr-smoke --smoke
```

This existing smoke is capped at2CPU updates for this config and freezes the backbone;
it does not compare model quality or validate CUDA training by itself. Synthetic GPU
forward/backward evidence and staged/resume unit tests supplement it. Do not substitute
synthetic test approvals for real data rights/experiment review.

With an actually completed review bound to that smoke/config/dataset, the USER can launch:

```powershell
.\scripts\skin-env-cv.ps1 --config artifacts/skin22/ablation-plan-v1/lower-head-lr.yaml train --dataset artifacts/skin22/prepared-v1 --output artifacts/skin22/lower-head-lr-seed42 --execute --approval .cache/skin22-reviews/lower-head-lr-seed42.json
```

Use `baseline.yaml` first with its own smoke/review/output. Never overwrite previous outputs.
Training prints epoch/batch/validation logs to the terminal. For simultaneous log persistence,
append `2>&1 | Tee-Object .cache/lower-head-lr-console.log`. No stdout redirection is built in.

Resume an INTERRUPTED env_cv run using the identical config and a fresh output directory:

```powershell
.\scripts\skin-env-cv.ps1 --config artifacts/skin22/ablation-plan-v1/lower-head-lr.yaml train --dataset artifacts/skin22/prepared-v1 --output artifacts/skin22/lower-head-lr-resumed --execute --approval .cache/skin22-reviews/lower-head-lr-seed42.json --resume artifacts/skin22/lower-head-lr-seed42/last-training.pt
```

Completed runs cannot be extended via resume. Subsequent calibration/evaluation commands:

```powershell
.\scripts\skin-env-cv.ps1 calibrate --dataset artifacts/skin22/prepared-v1 --model artifacts/skin22/lower-head-lr-seed42
.\scripts\skin-env-cv.ps1 evaluate --dataset artifacts/skin22/prepared-v1 --model artifacts/skin22/lower-head-lr-seed42
.\scripts\skin-env-cv.ps1 diagnose --dataset artifacts/skin22/prepared-v1 --model artifacts/skin22/lower-head-lr-seed42 --output artifacts/skin22/lower-head-lr-diagnostics
.\scripts\skin-env-cv.ps1 export --model artifacts/skin22/lower-head-lr-seed42
```

Default evaluation uses VAL; do NOT add `--consume-test` during selection. Calibration fits
CAL only; evaluation/diagnostics measure calibration on disjoint VAL. VAL is already used
for model selection, so it is not an unbiased final generalization claim. Freeze protocol,
model, preprocessing/calibration and abstention policy before final held-out assessment.

## Runtime and API measurements

Measured on env_cv,30samples after5warmups, concurrency1, fourCPU threads, warmed models.
Model-only inputs are seeded synthetic tensors. No training or TEST inference in benchmarks.

| Scope | p50 ms | p95 ms |
|---|---:|---:|
| PyTorch CPU model only | 19.30 | 23.35 |
| PyTorch CUDA model only | 5.10 | 6.82 |
| ONNX CPU model only | 4.87 | 5.86 |
| Grad-CAM CPU only | 94.06 | 104.16 |
| Grad-CAM++ CPU only | 118.94 | 146.30 |
| `/v1/predict` in-process, default Grad-CAM | 150.99 | 163.09 |
| Agent2images, XAI disabled | 47.17 | 51.14 |
| Agent2images, Grad-CAM++ | 313.25 | 329.84 |

Model throughputs:50.62/186.89/205.31images/s for CPU/CUDA/ONNX respectively, batch1.
CUDA peak allocated~38.25MiB; sampled process RSS across model probes~0.73–1.27GiB,
not isolated model memory/OS peak. Synthetic batch64 AMP/AdamW profile:723.34images/s,
2.84GiB peak allocated, all5measured updates finite, required headroom retained. This is
compute-only; DataLoader and real-data training throughput are not measured.

ONNX parity passed in env_cv; one-seeded-tensor max error3.35e-5, within existing tolerances.
The prior3probe export parity and regression export tests are retained.

API/Agent numbers exercise real model/application/upload/serialization/XAI through
TestClient, with an authenticated principal fixture, memory storage and unavailable-evidence
RAG/KG stubs. They exclude TCP/JWT verification and live retrieval/LLM services. RAG/KG
production latency is NOT MEASURED; fixture overhead is not reported as real RAG/KG latency.

For an authorized live API, supply a bearer token via environment and a permitted non-TEST
sample (never put tokens in logs/CLI arguments):

```powershell
.\scripts\skin-env-cv.ps1 benchmark-runtime --model artifacts/skin22/research-b0-5plus45 --output artifacts/skin22/live-predict-benchmark.json --dataset artifacts/skin22/prepared-v1 --api-url http://127.0.0.1:8000/v1/predict --image <permitted-validation-image> --samples 30
```

Set `SKIN_BENCH_TOKEN` securely beforehand. This path includes actual configured storage
and default XAI, JWT/upload/network. It does not benchmark a separate Agent endpoint or
certify live RAG/KG. These require a configured staging deployment.

## Gate and evidence status

Composite remains FAIL: validation accuracy74.51%<75%; latency has not been certified.
F1/recall/AUC/ECE checks pass. `skin_acceptance.json` provides a scalar122ms limit but no
endpoint, XAI mode, payload, concurrency or measurement scope. Define that acceptance
protocol before certification; do not silently equate it to model-only or two-image Agent
timings. The local default-XAI predict p95 already exceeds122ms under its stated scope.
No numerical gate, clinical/OOD/human-review mechanism or authentication was weakened.

Model is RESEARCH_ONLY; best NEW configuration NOT_ESTABLISHED. Rights/provenance review,
real data experiments, multi-seed confirmation, live E2E and clinical/OOD validation remain.

MLflow experiment `skin22-research` now includes:
- diagnostics `ff527c71fc434afc8116d33fec58eee2`;
- model benchmark `5bf265a8a9444905bc993a2158db7a7a`;
- local API/Agent benchmark `7a206f5f51fc470b8deb6f30519c73d8`;
- separate batch32/48/64 synthetic profiling runs.

Evidence: `artifacts/skin22/generalization-audit-v1/`, `ablation-plan-v1/`,
`env-cv-runtime-benchmark.json`, `env-cv-local-api-benchmark.json`,
`env-cv-synthetic-batch-profile.json`; tests/logs under `.cache/skin22-final/env-cv-*`.

Final env_cv verification: **113 passed /0 failed**,16 dependency deprecation warnings,
41.12seconds (`env-cv-ablation-tests.xml`/`.log`). Includes ML/Agent/preprocessing,
rights/audit gates, exact synthetic staged/resume checks for cosine and plateau,
single-factor isolation, confidence-error accounting, HTTP sample guard and architecture.
Ruff lint/format and compileall passed. CLI wrapper help/model benchmark/profile executed
successfully. Frozen model and manifest SHA values were rechecked unchanged. These tests
do not establish a new model's medical performance. No production source/config or API
contracts outside this module were changed; no frontend files were edited.

## Frozen validation metrics by source class

| Class | Precision | Recall | F1 | VAL images |
|---|---:|---:|---:|---:|
| Acne | 0.8256 | 0.8659 | 0.8452 | 82 |
| Actinic_Keratosis | 0.7037 | 0.7103 | 0.7070 | 107 |
| Benign_tumors | 0.7500 | 0.7800 | 0.7647 | 150 |
| Bullous | 0.7206 | 0.6447 | 0.6806 | 76 |
| Candidiasis | 0.8000 | 0.7778 | 0.7887 | 36 |
| DrugEruption | 0.6479 | 0.6216 | 0.6345 | 74 |
| Eczema | 0.7143 | 0.7197 | 0.7170 | 132 |
| Infestations_Bites | 0.6119 | 0.5694 | 0.5899 | 72 |
| Lichen | 0.6622 | 0.6447 | 0.6533 | 76 |
| Lupus | 0.5870 | 0.6136 | 0.6000 | 44 |
| Moles | 0.6585 | 0.5745 | 0.6136 | 47 |
| Psoriasis | 0.7568 | 0.7568 | 0.7568 | 111 |
| Rosacea | 0.7083 | 0.8718 | 0.7816 | 39 |
| Seborrh_Keratoses | 0.7903 | 0.7656 | 0.7778 | 64 |
| SkinCancer | 0.6914 | 0.5714 | 0.6257 | 98 |
| Sun_Sunlight_Damage | 0.4074 | 0.5238 | 0.4583 | 42 |
| Tinea | 0.6596 | 0.7381 | 0.6966 | 126 |
| Unknown_Normal | 0.9668 | 0.9790 | 0.9729 | 238 |
| Vascular_Tumors | 0.6620 | 0.6104 | 0.6351 | 77 |
| Vasculitis | 0.7581 | 0.7344 | 0.7460 | 64 |
| Vitiligo | 0.8627 | 0.8800 | 0.8713 | 100 |
| Warts | 0.8158 | 0.7848 | 0.8000 | 79 |
