# Skin22 notebook review and validation diagnostics

Reviewed 2026-12-13: all56 cells (27code) in
`skin-disease-classification-with-efficientnet.ipynb`, including saved outputs, against
the existing EfficientNet-B0 pipeline and frozen research run. Notebook source was not
executed: its training cells use the source TEST for model selection. No retraining,
model/config/threshold change or TEST inference was performed in this review.

## Techniques and disposition

| Notebook cells (zero-based) | Technique | Current status / appropriate action |
|---|---|---|
| 2–12 | CUDA, ImageFolder/DataLoader, label counts, sample/shape inspection | CUDA/loaders and per-class source audit already implemented. Shape checks after resize only verify transform output, not original image integrity. Review representative TRAIN images per class rather than only the first5 folder-sorted examples. |
| 14,46,48 | Inverse-frequency weighted CE; pretrained transfer learning; AdamW | Already implemented. Current class weights use retained TRAIN groups. Notebook/library/head differences mean the experiments are not exact replications. Do not combine weighted CE with aggressive oversampling without a controlled experiment. |
| 6,44 | Flip, rotation10degrees | Existing augmentation has flip, rotation15degrees and mild ColorJitter. A notebook-like lighter recipe is a valid single-factor ablation; improvement is not demonstrated. Keep validation deterministic and current ImageNet channel-wise normalization. |
| 16–20,48–50 | ReduceLROnPlateau, early stopping and best checkpoint | Existing staged cosine/patience8/Macro-F1 selection already serve those purposes. Plateau on validation Macro-F1 can be compared in a separate experiment; it is not proven better than cosine. Do not switch checkpoint selection to accuracy merely to pass one gate. |
| 22–24,52 | Classification report and confusion matrix | Already available for the frozen validation set. Source-label review is needed for clinically overlapping categories. No label edits are justified by model disagreement alone. |
| 26,28 | Sort misclassified examples by high/low confidence | Applied as calibrated validation error CSV, highest confidence first; the reverse order supplies the low-confidence view. Next inspect TRAIN lookalikes and validation failures with authorized clinical review, without relabeling or excluding hard validation cases to inflate scores. |
| 30,33 | Per-class ROC and Precision–Recall plots/AP | Applied to frozen validation logits. PR exposes weak classes that high one-vs-rest ROC AUC can obscure. This diagnoses the model; it does not improve weights by itself. |
| 37,39 | Single/batch Grad-CAM on ResNet18 | B0 Grad-CAM/Grad-CAM++ already tested. Inspect failure heatmaps for background/watermark focus; localization correctness still needs qualified review. Batch visualization is useful diagnostics, not accuracy improvement by itself. |
| 54–55 | Narrative comparison and clinical claims | Saved outputs are reference material, not independently reproduced benchmark or clinical evidence. |

Notebook has no MixUp, CutMix, TTA, model ensembling, temperature scaling or OOD evaluation;
these should not be attributed to this notebook. No new backbone or framework was added.

## Notebook pitfalls not to reproduce

- EfficientNet cell44 calls source `test` the validation set; cell50 selects weights,
  adjusts LR and early stops on it. Cell52 evaluates the same set. Its saved accuracy
  0.7658 is a model-selection result, not independent final-test evidence.
- ResNet cell18 random-splits one dataset instance carrying random training transforms;
  its validation subset therefore receives augmentation. No seeded group-aware split or
  duplicate audit is present there.
- EfficientNet normalization repeats0.485 and0.229 across all channels. Existing pipeline
  consistently uses mean[0.485,0.456,0.406], std[0.229,0.224,0.225].
- EfficientNet cell53 plots `y_true/y_pred/class_names` from earlier ResNet state rather
  than its newly collected `all_labels/all_preds/train_ds.classes`. The plotted confusion
  matrix can therefore describe the previous model in a sequential notebook session.
- ResNet Grad-CAM hooks target `model.layer4[-1].conv2`; these cannot be copied unchanged
  into B0. CAM normalization also divides by its maximum without a zero-map guard.
- Saved outputs use original13,898TRAIN/1,546TEST. Current audited manifest has9,602TRAIN,
  1,934VAL,1,288CAL,1,457TEST after conservative filtering. Scores are not comparable on
  identical examples/protocols; neither superiority nor leakage-caused inflation is proven.

## Why the composite quality gate fails

Source: `configs/skin_acceptance.json`, `src/medical_ai/ml/skin/quality.py` and frozen
`artifacts/skin22/research-b0-5plus45/val-evaluation.json`.

| Check | Measured validation result | Required | Outcome |
|---|---:|---:|---|
| Accuracy | 0.745088 (1441/1934) | >=0.75 | FAIL |
| Macro F1 | 0.714395 | >=0.65 | PASS |
| Macro recall / balanced accuracy | 0.715379 | >=0.65 | PASS |
| Multiclass AUC | 0.956218 | >=0.75 | PASS |
| Calibrated ECE | 0.032990 | <=0.08 | PASS |
| Full request p95 latency | unavailable | <=122ms | NOT MEASURED; counts as not passing |

Accuracy is0.4912 percentage points below threshold; at least1451/1934 correct would be
needed (10more than observed). This arithmetic is not a reason to relax the gate or tune
against individual holdout labels. Numeric checks are conjunctive. ONNX's synthetic
model-only p95 of9.23ms excludes API/upload/Grad-CAM/RAG/KG and cannot replace request timing.
The composite remains FAIL even if a later valid latency measurement passes.

Clinical release has additional independent holds: no external clinical/OOD validation,
unverified patient identity independence, source annotation/rights-chain limitations and
taxonomy_reviewed=false. Passing six numeric checks alone would not clear those holds.
`Unknown_Normal` is not an OOD detector or proof of healthy skin.

## Error evidence and likely next experiments

At epoch46, training accuracy was99.9688%, validation-device accuracy74.5605%; frozen
CPU FP32 reevaluation is74.5088%. This large train/validation gap suggests a generalization
problem; training alone is not evidence of better validation performance. TRAIN loss uses
weighted CE plus smoothing while recorded validation loss is unweighted unsmoothed CE;
their absolute values must not be treated as an apples-to-apples loss gap.

Validation F1: Sun_Sunlight_Damage45.83% (42examples), Infestations_Bites58.99% (72),
Lupus60.00% (44), Moles61.36% (47), SkinCancer62.57% (98). SkinCancer recall57.14% means
42/98 examples with that source label received another top1 label. Confusions include
SkinCancer→Benign_tumors8, SkinCancer→Vascular_Tumors7 and Psoriasis→Eczema7. These
are observed classification errors, not independently verified clinical diagnoses.

New per-class PR diagnostics: macro AP76.05%; Sun_Sunlight_Damage AP49.06%, Moles59.65%,
Infestations_Bites60.88%, Lupus62.28%. Some wrong predictions exceed98% calibrated confidence.
Low aggregate ECE does not guarantee individual or subgroup safety. Temperature scaling
preserves argmax, so it cannot fix top1 accuracy.

Recommended order, retaining the current dataset/B0 architecture and untouched TEST:

1. Review high-confidence errors, class confusion and Grad-CAM; distinguish source-label
   ambiguity from background shortcuts and ordinary failures. Do not auto-relabel data.
2. Predeclare a small single-factor experiment budget: lighter notebook-like augmentation;
   then lower fine-tune head LR (currently10x backbone and reset at stage transition).
   These are hypotheses, not established causes or promised improvements.
3. Optionally compare notebook's plateau scheduling against cosine on validation Macro-F1,
   keeping seed, manifest, compute budget and other settings fixed. Keep class weighting
   and safety/calibration provenance intact. Do not change several knobs in one run.
4. Measure authenticated request latency with an explicit scope/concurrency/hardware and
   XAI/evidence-service configuration. Keep live-service E2E distinct from local stubs.
5. Freeze model/preprocessing/calibration/abstention and evaluation protocol before one
   separately authorized final TEST assessment. Current accuracy failure is not caused
   by not evaluating TEST, and TEST must not become an optimization oracle.

No new training was launched by this review; it establishes diagnostic evidence and a
bounded next-experiment plan rather than silently replacing the current checkpoint.

## Reproducible review evidence

`.cache/skin22-final/notebook-review.py` ran successfully with the existing training
interpreter and shared project dependencies. It checked model/manifest/calibration bindings,
selected onlyVAL, reproduced exactly1441correct/493errors, generated per-class ROC/PR,
cached validation logits, and exported calibrated error rankings. No fitting occurred.

Evidence: `.cache/skin22-final/notebook-review/review-evidence.json`,
`notebook-cell-inventory.json` (all56cell sources), `validation-roc.png`,
`validation-precision-recall.png`, `validation-errors-high-confidence-first.csv`,
`validation-predictions.csv`, `validation-logits.npz`; log `notebook-review.log`.
MLflow diagnostic child run: `9bb5553f2d2b45ad8b96e51e35da0896`.
The source notebook was read, not rerun. Production source/config, model and TEST were unchanged.

API semantics checked against PyTorch documentation:
[ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html)
and [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
