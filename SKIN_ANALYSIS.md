# Skin Disease Classification — research training and validation

Current protocol update2026-12-14: user requested Accuracy>=70% (acceptance version2).
See [versioned gate change and reassessment](SKIN_QUALITY_GATES.md). Retained experiment/
audit results below use version1 (75% accuracy); historical receipts are not overwritten.

Latest generalization continuation on `env_cv`: see [controlled experiments and run guide](SKIN_GENERALIZATION.md).
No new full training was launched;113 relevant ML/Agent/architecture tests passed. The
existing model and split remain frozen; additional error/CAM and scoped runtime/API
measurements are documented there. Clinical release remains blocked.

Updated 2026-12-13. Dataset: **pacificrm/skindiseasedataset version6**, same22 classes and
frozen manifest. Model: **EfficientNet-B0 only**. Architecture/infrastructure reused;
no new backbone, dataset substitution, frontend or production model release.

**Full research training completed: 50 epochs; post-training engineering validation completed.** The user supplied the official Kaggle source and explicitly instructed that no further manual approval is needed for the open-source dataset. Execution uses the published CC0 declaration, with independent rights-chain/physician-label verification still unestablished and clinical release blocked.

## Dataset rights, provenance and audit

[Official dataset](https://www.kaggle.com/datasets/pacificrm/skindiseasedataset).
Current Kaggle API snapshot confirms version6, creator Prashant Kumar Mishra and declared
**CC0: Public Domain**. Snapshot: `.cache/skin22-final/kaggle-metadata-current.json`.
Pinned acquisition provenance remains unchanged in `artifacts/skin22/source/`.
This uploader declaration alone does not verify the rights chain or physician annotation
protocol for each original image. The archive has no supplied patient/lesion mapping.
Independent original-image rights and physician-label provenance remain unverified; the user instructed research execution using the publisher-declared CC0 source.
No origin is inferred solely from a filename or from a different website's licensing rules.

A new complete source-to-manifest audit reconciled every original path and decoded image.
No original image, frozen manifest, split, checkpoint or historical experiment was changed.

**15,444 original = 14,281 retained + 1,163 excluded from the manifest.**
The1163 exclusions comprise **949 quarantine candidates +211 pixel copies +3 low-resolution
images**, rather than1163 entries in the original quarantine.csv. Primary reasons have an
explicit precedence and are mutually exclusive, so totals do not double-count candidates:

| Reason | Images |
|---|---:|
| Near-duplicate candidate group with conflicting labels | 769 |
| TRAIN member of a group crossing original TRAIN/TEST | 180 |
| Additional exact pixel duplicate within its source split | 211 |
| Below96px resolution threshold | 3 |
| Other invalid/decoder-corrupt images | 0 |

| Source class | Original | Retained | Excluded | Label conflict | TRAIN/TEST overlap | Pixel copy | Low resolution |
|---|---:|---:|---:|---:|---:|---:|---:|
| Acne | 658 | 608 | 50 | 43 | 2 | 5 | 0 |
| Actinic_Keratosis | 831 | 780 | 51 | 35 | 9 | 7 | 0 |
| Benign_tumors | 1214 | 1121 | 93 | 84 | 1 | 8 | 0 |
| Bullous | 559 | 530 | 29 | 19 | 10 | 0 | 0 |
| Candidiasis | 275 | 257 | 18 | 13 | 1 | 4 | 0 |
| DrugEruption | 608 | 548 | 60 | 41 | 15 | 4 | 0 |
| Eczema | 1122 | 981 | 141 | 64 | 16 | 61 | 0 |
| Infestations_Bites | 584 | 530 | 54 | 37 | 4 | 13 | 0 |
| Lichen | 614 | 557 | 57 | 54 | 1 | 2 | 0 |
| Lupus | 345 | 329 | 16 | 9 | 3 | 4 | 0 |
| Moles | 401 | 354 | 47 | 38 | 4 | 5 | 0 |
| Psoriasis | 908 | 819 | 89 | 58 | 10 | 21 | 0 |
| Rosacea | 282 | 280 | 2 | 1 | 0 | 1 | 0 |
| Seborrh_Keratoses | 506 | 466 | 40 | 31 | 2 | 7 | 0 |
| SkinCancer | 770 | 720 | 50 | 35 | 1 | 14 | 0 |
| Sun_Sunlight_Damage | 346 | 310 | 36 | 32 | 3 | 1 | 0 |
| Tinea | 1025 | 927 | 98 | 69 | 10 | 19 | 0 |
| Unknown_Normal | 1840 | 1765 | 75 | 11 | 60 | 1 | 3 |
| Vascular_Tumors | 603 | 570 | 33 | 21 | 4 | 8 | 0 |
| Vasculitis | 513 | 477 | 36 | 32 | 1 | 3 | 0 |
| Vitiligo | 796 | 769 | 27 | 6 | 19 | 2 | 0 |
| Warts | 644 | 583 | 61 | 36 | 4 | 21 | 0 |

The first two reasons sum to949. dHash Hamming≤2 produces candidate components, not
clinical proof that two views belong to one patient or that a diagnosis is wrong.
There are92 raw candidate groups with conflicting labels and173 groups spanning source
TRAIN/TEST. They remain available for reviewer inspection in `duplicate-review.json`.
All conflicting candidates are excluded; source TRAIN members of cross-holdout groups
are excluded. No automatic clinical relabeling or patient-ID invention occurred.

Prepared distribution: **train9,602 / validation1,934 / calibration1,288 / test1,457**.
Per-class/per-split counts and all reasons are in
[CSV](.cache/skin22-final/dataset-audit/class-distribution.csv).
An image-level ledger accounts for all15,444 paths in `image-ledger.csv`.
Recomputed retained paths exactly match the existing prepared manifest.
Cross-split byte-hash, pixel-hash, near-group and group-ID violations: **0**.
Patient independence and exhaustive perceptual independence remain unverified.

The original TEST was contaminated; the prepared TEST is a filtered source holdout,
with surviving TEST members retained in TEST and no TRAIN images promoted to TEST.
TEST image inspection here is dataset-quality auditing, not model inference, metric tuning
or threshold selection. No new TEST inference occurred. Predefined filtering still requires
review for research reporting and does not make this an unchanged official benchmark.

Manifest SHA256 stays:
`75bdb0f7a498732c43684667269c5491a3b31d4ae983df152b7d08281fe85ab1`.
Audit/ledger/mapping/provenance and validation hashes are recorded in
`.cache/skin22-final/dataset-audit/audit.json`. VALIDATED on the prepared receipt denotes
structural engineering checks, not approval of data rights, clinical labels or release.

## Mapping, preprocessing and checkpoint review

Original ordered IDs0–21 and English/Vietnamese names are unchanged. UTF-8 is explicit;
checkpoint class order, mapping, image size, normalization and SHA are verified at load.
Read-only review of the existing research checkpoint confirmed22 classes, expected mapping/
normalization and finite tensors (`checkpoint-review.json`). It is not clinically qualified.

RGB224×224 uses ImageNet mean[.485,.456,.406], std[.229,.224,.225]. EXIF is transposed.
Augmentation runs only for training; validation/calibration/test transforms are deterministic.
A double-resize inconsistency was fixed: runtime now applies the shared transform once to
the native image, matching the training/calibration loader's bilinear resize. A non-square
image test asserts tensor equality. Visualization resizing is separate from model input.
The historical preprocessing identifier remains for compatibility; no new transform recipe.

`Unknown_Normal` remains source class17. It is not OOD detection, a universal negative,
or confirmation that a user is healthy. Existing abstention, authorization, audit and
clinician-review guards remain unchanged; this tool cannot diagnose certainly or prescribe
from classifier output. The classifier receives only images. Optional caller history reaches the Agent/RAG/KG
context separately; no clinical metadata is invented from images.

## Overfit/smoke review and quality status

Existing evidence was reviewed rather than relabeled as a new experiment:

- Prior4-image frozen-pretrained-feature/head-only100-step capacity check: accuracy100%,
  loss3.1145→0.0. This is limited head capacity evidence, not22-class learning or full-backbone
  qualification. The historical receipt was imported into MLflow with an explicit
  HISTORICAL_EVIDENCE_IMPORT_NOT_NEW_TRAINING tag.
- Prior2-CPU-batch medical-image smoke: finite loss3.23145, validation accuracy11.79%,
  macro-F1 3.73%, balanced accuracy8.92%. **Composite release quality gates FAIL.**
  Original config had batch32/head3; it does not authorize the changed5+45/batch64 plan.
- Current synthetic GPU probes use full B0 forward/backward/AdamW/AMP with deterministic
  algorithms, finite loss/gradient norms and real optimizer updates. They are technical
  compute checks, not new medical-image smoke or classification benchmarks.
- A current unit simulation interrupts after the head stage and resumes the same MLflow
  run. History, stage LR, weights and optimizer steps match uninterrupted training exactly;
  the backbone is frozen in head epochs and receives gradients/weight updates after unfreeze.
  MLflow records FAILED at interruption and FINISHED after successful resume. This exact
  equality evidence uses a small test model/CPU/num_workers0, not a full B0 medical experiment.

The old24.97%accuracy/14.61%macro-F1 figures are not comparable without their frozen
checkpoint/manifest/protocol; no improvement claim or test-based tuning is made.

## Prepared training plan and GPU profile

`configs/skin22.yaml`: **5 classifier-head epochs + at most45 fine-tuning epochs**, max50.
Head epochs complete before fine-tuning early stopping. Backbone BatchNorm stays in eval
while frozen. Fine-tuning unfreezes the backbone, resets the stage cosine schedule and
patience. Best checkpoint is selected by validation macro-F1 across the run.

AdamW backbone LR1e-4/head LR1e-3, weight decay.01, label smoothing.05, CUDA AMP,
gradient clipping1, early stopping patience8 in fine-tuning, deterministic seed42,
workers4, CPUthreads4, batch64. Weighted cross-entropy uses TRAIN group counts; no class-
balanced sampler is simultaneously enabled for this profile. Validation/calibration/TEST
never participate in training weights or checkpoint selection.

Measured RTX5060Ti16GB, Torch2.14.1cu130, synthetic full-backbone AMP/AdamW compute,
3warmups/5timed updates per candidate, deterministic settings matching the trainer:

| Batch | Images/s | Peak allocated GiB | Successful timed updates |
|---|---:|---:|---:|
| 32 | 546.13 | 1.52 | 5/5 |
| 48 | 436.04 | 2.21 | 5/5 |
| 64 | 593.44 | 2.90 | 5/5 |

Batch64 was the fastest measured candidate and retains ample GPU headroom. This is a
short compute benchmark, not proof of an optimal convergence batch or end-to-end data-loader
throughput. Windows workers4/pinned-memory throughput still needs real-data observation.
Do not change batch or learning rates mid-resume; a changed config requires new review.

## MLflow and resume behavior

Training tracking begins before model initialization, logs config/manifest identity, stage,
LRs, loss, train/validation metrics, gradient norms, AMP skips and checkpoints/progress.
Native MLflow context records failures. Overfit and batch-profile experiments also track
scope/metrics. Dataset audit and imported historical evidence are clearly labeled separately.
Old run history is preserved; no imported receipt is represented as new training.

Every completed epoch saves atomic `last-training.pt` plus SHA sidecar and `progress.json`.
The resume checkpoint includes current and best model states, optimizer, stage scheduler,
AMP scaler, epoch/stale/history/update counts, Python/NumPy/Torch/CUDA/loader RNG states,
config/manifest/validation identities and the MLflow run ID. Best-serving `model.pt` remains
a separate inference artifact with the existing contract.

Resume requires a fresh output directory and the same approved config, dataset, PyTorch
version and scope. Completed/early-stopped experiments, changed receipts or corrupted
checkpoints are refused. A smoke checkpoint cannot become full training through resume.
Recovery is at completed-epoch boundaries; an incomplete batch is replayed from that epoch.
Cross-hardware bitwise equivalence is not claimed. No active deployment points at these files.

## Commands and approval prerequisites

From the AI repository, set the existing CUDA environment. Current host uses the established
GPU environment plus shared locked dependencies; clean independent CUDA provisioning remains
a reproducibility task. Never use a CPU-only environment to silently run full CUDA training.
Use fresh output directories. Raw/reference images and runtime artifacts remain Git-ignored.

```powershell
$env:PYTHONPATH='.venv-training/Lib/site-packages;.venv/Lib/site-packages;src;.'
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli audit --dataset artifacts/skin22/prepared-v1 --output .cache/skin22-audit-new
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli profile-batch --output .cache/skin22-batch-new.json
# After rights review, create matching overfit/smoke evidence for this exact configuration:
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli overfit --dataset artifacts/skin22/prepared-v1 --output artifacts/skin22/overfit-5plus45.json
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli train --dataset artifacts/skin22/prepared-v1 --output artifacts/skin22/smoke-5plus45 --smoke
# Only after all reviewed gates pass:
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli train --dataset artifacts/skin22/prepared-v1 --output artifacts/skin22/research-b0-5plus45 --execute --approval <reviewed.json>
# Resume an interrupted run into a fresh directory, with the same approval/config:
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli train --dataset artifacts/skin22/prepared-v1 --output artifacts/skin22/research-resumed --execute --approval <reviewed.json> --resume <run>/last-training.pt
```

Smoke remains a bounded1–4 CPU-batch engineering check with frozen backbone, not5+45 training.
The current config's hash invalidates the old smoke/approval receipts; no stale evidence is reused.

A concrete unapproved review template is at
`.cache/skin22-final/full-training-review.template.json`. It already binds current config,
manifest, validation receipt and completed audit hashes. Rights evidence and matching new
smoke fields stay empty. Required approvals: approved/reviewed_by/reviewed_at,
taxonomy_reviewed, upstream_rights_reviewed, dataset_audit_reviewed. Required evidence:
config_sha256, manifest_sha256, validation_sha256, audit_receipt/audit_sha256,
data_rights_evidence/data_rights_sha256, smoke_training_receipt/smoke_training_sha256.
A positive checkbox without the matching physical evidence file does not pass.
No real approval was generated; `preflight.json` records BLOCKED.

## Evaluation, export and Agent validation

Existing evaluation is prepared: accuracy, macro/weighted F1/precision/recall, balanced
accuracy, top3/top5, per-class report/specificity/confusion, calibration ECE/Brier/NLL,
reliability plot, group-bootstrap scope, subgroup limits and separate SkinCancer/Lupus/
Vasculitis review. Temperature fits only calibration; validation is the default evaluation.
TEST inference requires explicit final `--consume-test`, never hyperparameter tuning.

```powershell
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli calibrate --dataset artifacts/skin22/prepared-v1 --model <research-run>
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli evaluate --dataset artifacts/skin22/prepared-v1 --model <research-run>
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli export --model <research-run>
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli benchmark --model <research-run>
.venv-training/Scripts/python.exe -m medical_ai.ml.skin.cli predict --model <research-run> --image <image.jpg> --output .cache/prediction.json --top-k 5 --xai gradcam
```

## Completed research run and validation

Training run `24223a2c0cf54e53b5ea2a67a4410a9f` is **FINISHED**. Completed all50 epochs
(5head +45fine), 7,546 optimizer updates, 3,220.28seconds (~53m40s), CUDA peak allocated
3,101,820,416bytes (~2.89GiB). Best validation checkpoint: epoch46, training-device
macro-F1 0.714769 and accuracy0.745605. Selected model SHA256:
`57658b471b5eb2469b34300562642cdd9c63d18ea1a70178e55564b1e6ffc9b8`.
Output: `artifacts/skin22/research-b0-5plus45/`. `model.pt` is the selected inference model;
`last-training.pt` preserves final resume state. No TEST inference/tuning occurred.

The user explicitly instructed research execution with the open-source dataset. The
hash-bound `.cache/skin22-final/research-execution.json` binds that instruction, public
CC0 source, frozen audit, configuration and matching current smoke. It is an internal
execution/provenance record, not independent image-rights or clinical certification.
No gate code, safety mechanism or numerical threshold was disabled.

Post-validation run `9e7f059a5f4545bf98914fd12f5e947a` is **FINISHED**, linked as a child
in MLflow. Temperature scaling fitted only the1,288-image calibration split (T=0.808506).
CPU FP32 evaluation of the selected checkpoint on1,934 validation images gives:

| Metric | Result |
|---|---:|
| Accuracy | 74.5088% |
| Macro F1 | 71.4395% |
| Balanced accuracy | 71.5379% |
| Top3 / Top5 accuracy | 86.7115% /90.5377% |
| Calibrated ECE | 3.2990% |
| Multiclass AUC | 95.6218% |

Training-device and CPU reevaluation metrics differ slightly; both actual measurements
are retained, rather than substituting the larger number into the final gate.
Classification report, confusion matrix and reliability plot are stored with the model.
SkinCancer recall is57.14% (98validation examples), Lupus61.36% (44), Vasculitis73.44% (64);
aggregate scores do not establish safe clinical recognition of these conditions.

- ONNX parity **PASS** on3 tensor probes; max absolute error2.15e-6. This is numeric parity,
  not dataset or clinical-quality evidence.
- Grad-CAM and Grad-CAM++ both AVAILABLE on actual validation images.
- FastAPI/ONNX Runtime/LangGraph two-image integration **PASS**: HTTP200, calibrated
  bilingual predictions, review/release guards and uploaded-image cleanup verified.
  RAG/KG evidence and storage use local test doubles; live external-service E2E remains
  unverified. No invented patient history was attached to dataset images.
- CPU ONNX model-only benchmark: p50 7.75ms, p95 9.23ms,30 samples after5 warmups,
  fourthreads. Synthetic tensor timing excludes upload/network/Grad-CAM and is not an
  end-to-end API-latency gate measurement.

**Composite quality gate FAIL / clinical release BLOCKED:** accuracy74.51% is below75%;
full request latency is unmeasured. Macro-F1, macro recall, AUC and ECE numeric gates pass.
Independent OOD/clinical/external-site validation, patient-level independence and original
annotation/rights provenance remain unestablished. `Unknown_Normal` is neither OOD nor
confirmation of healthy skin. No automatic deployment occurred.

## Verification and remaining work

Final regression suite: **677 passed /10 skipped /0 failed** (52dependency warnings),
`.cache/skin22-final/acceptance.xml` and `.log`. Five additional targeted console/resume
checks passed after the logging-only change (`console-tests.xml`). Ruff lint/format,
compileall, offline UV lock and CPU/CI requirement export checks passed. All156 baseline
frontend hashes are unchanged. No new dependency/backbone or frontend change was added.

Post-training evidence: `.cache/skin22-final/research-validation.json` and
`post-training.log`; model directory contains `training.json`, `calibration.json`,
`val-evaluation.json`, confusion/reliability plots, `onnx-parity.json`, `benchmark.json`
and `quality_gate.json`. Full class/reason ledger remains in `dataset-audit/`.

Remaining work: investigate validation errors/class confusion without consulting TEST;
measure complete authenticated request latency and live-service integration; independent
clinical/OOD/data-source review before any release. TEST remains reserved for a separately
frozen final assessment. Historical evidence and pre-completion report are retained under
`.cache/skin22-final/` and earlier caches.

## Viewing this run

MLflow UI is available on http://127.0.0.1:5000 and the completed training run is
http://127.0.0.1:5000/#/experiments/1/runs/24223a2c0cf54e53b5ea2a67a4410a9f .
Metrics include loss, val_loss, val_accuracy, val_macro_f1, gradient_norm_max,
amp_skipped_updates and stage learning rates; refresh the page for newly completed epochs.

For manual UI startup when it is not already running:
` .venv/Scripts/python.exe -m mlflow ui --backend-store-uri sqlite:///artifacts/skin22/mlflow.db --host 127.0.0.1 --port 5000 --workers 1 `.
It reads the existing local store; it does not start another trainer.

Console logging was added for new/resumed processes: preflight, run/device/config summary,
epoch/stage/LRs, first/every25th/last batch, validation, checkpoint and early stopping.
Printing flushes immediately. A running Python process keeps its already loaded trainer;
this change does not retroactively add logs to that run. Its shell
redirects stdout/stderr into `.cache/skin22-final/research-training.log`, while its structured
`progress.json` and MLflow metrics are retained. No restart was performed for logging.
Five targeted pipeline/resume/logging tests passed (`console-tests.xml`).

`last-training.pt` is a binary PyTorch resume checkpoint, not a log/text document. A file
previewer's Torch-not-installed message does not mean the training interpreter lacks Torch;
the project CPU interpreter and active CUDA job were verified independently.
