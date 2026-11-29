# AI-07 Vision Reliability and OOD Governance

## Current decision

The current HAM10000 model remains fail-closed. The checked-in manifests have
cross-split `lesion_id` overlap: train/validation 374, train/test 366, and
validation/test 56. Therefore the validation set is not eligible for fitting a
temperature and the test set is not an independent held-out evaluation for the
already-trained checkpoint.

Historical metrics (including ECE 0.36029) remain useful for debugging but are
not accepted as independent clinical-quality evidence. AI-07 does not create a
calibration or OOD threshold artifact from these splits.

## Reproducible evaluation protocol

1. Deduplicate source metadata and assign every `lesion_id` to exactly one
   split before copying images. Persist source metadata hash, seed, group key,
   split manifest hashes and class distributions.
2. Retrain the existing architecture on the new training split. Do not move
   the current checkpoint onto new splits and call the result independent.
3. Generate complete logits on validation and held-out test splits. Fit a
   single temperature only on validation logits.
4. Freeze the calibration artifact with model, preprocessing and validation
   manifest SHA-256 identities. Evaluate ECE, Brier, NLL, classification and
   selective-risk metrics on test without refitting.
5. Curate a licensed, PHI-free OOD validation cohort with non-dermatology,
   unsupported modality, clinical/smartphone and corrupted images. Keep a
   separate external OOD test cohort. Record source/site/device metadata only
   when supplied by the dataset; do not infer skin tone or demographic labels.
6. Select the MSP threshold on OOD validation, then report AUROC, TPR and
   FPR@95 on external OOD test. If either cohort is absent, retain
   `OOD_NOT_VALIDATED`.

The executable entry point is `scripts/evaluate_vision_reliability.py`. It
audits split leakage before reading logits and exits without trust artifacts
when the audit fails.

## Runtime policy

`vision-reliability-v1` orders hard failures before confidence decisions:

`MODEL_UNAVAILABLE → INVALID_IMAGE → OUT_OF_SCOPE → CALIBRATION_UNAVAILABLE → OOD_NOT_VALIDATED → LOW_CONFIDENCE → REVIEW_REQUIRED`.

Human review never changes an unavailable or mismatched calibration/OOD
artifact into an approved result. Every result still requires review and is
not a diagnosis. Raw images are not placed in LangGraph checkpoint state.

## Artifact retention and encryption runbook

- `SKIN_ARTIFACT_RETENTION_DAYS` controls Grad-CAM expiry and must be positive.
- `DELETE /v1/vision/artifacts/{artifact_id}` is restricted to tenant-scoped
  admin/service identities and deletes both image and metadata objects.
- Configure `S3_SERVER_SIDE_ENCRYPTION=AES256`, or use `aws:kms` together with
  `S3_KMS_KEY_ID`. KMS policies should permit only the service runtime and a
  separately controlled deletion operator.
- Enable bucket versioning according to the legal deletion policy, define
  lifecycle cleanup for expired objects, rotate KMS keys, and test restore and
  crypto-shredding procedures before real data.
- Audit and metrics contain hashes/statuses only, never raw images or patient
  identifiers.

## Remaining validation blockers

- Leakage-free retraining and independent held-out evaluation.
- Licensed external OOD validation/test datasets.
- Approved prediction reference distribution and drift alert threshold.
- Grad-CAM deletion/occlusion and parameter-randomization faithfulness study on
  a leakage-free cohort.
- Site/device/subgroup evaluation with supplied, sufficiently populated
  metadata groups.
