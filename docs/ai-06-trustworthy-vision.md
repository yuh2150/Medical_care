# AI-06 Trustworthy Vision Runtime

## Runtime contract

The service loads the audited local `model_best.pt` checkpoint with
`torch.load(..., weights_only=True)`. It validates the seven-class mapping,
224x224 ImageNet preprocessing contract, classifier dimensions, and a SHA-256
artifact identity before inference. It does not download a model or call an
external provider.

The current checkpoint may produce a class and raw softmax score, but every
result is `ABSTAINED`. The existing evaluation gate failed calibration
(`ECE=0.3602936361669428`, configured maximum `0.08`), and no validated
temperature-scaling or OOD threshold artifact exists. Consequently:

- `raw_model_score` is never presented as calibrated clinical confidence;
- `calibrated_confidence` is `null`;
- `calibration_status` is `CALIBRATION_UNAVAILABLE`;
- OOD is treated as unvalidated, not inferred from an arbitrary threshold;
- all results require clinician review and are explicitly not diagnoses.

## Grad-CAM and artifacts

Grad-CAM uses gradients and activations from the final ViT block's
`layernorm_before`, where patch tokens still influence the CLS classifier via
self-attention. A failure to capture a finite non-empty heatmap returns
`EXPLANATION_UNAVAILABLE`; the service never fabricates a placeholder.

Images are signature/MIME/size/pixel validated and re-encoded to strip EXIF.
Stored images and Grad-CAM outputs use tenant-hashed namespaces. Public APIs
return opaque image/artifact identifiers, never object-store or checkpoint
paths. The artifact read endpoint re-applies tenant authorization.

## API additions

- `POST /v1/predict` keeps existing fields and adds status, raw/calibrated
  score separation, artifact provenance, abstention, warning, review, and
  Grad-CAM artifact fields.
- `POST /v1/jobs` returns an opaque `image_id`; the internal input URI is not
  exposed.
- `GET /v1/jobs/{job_id}/result` returns `gradcam_artifact_id` instead of an
  internal report URI.
- `GET /v1/vision/artifacts/{artifact_id}` returns a tenant-authorized PNG.

## Operational limits before clinical use

Calibration and external OOD datasets must be versioned and evaluated against
predeclared acceptance criteria. Retention/deletion policy for source images
and explanations must be configured for the deployment jurisdiction. The
current HAM10000 metrics are research evaluation evidence only and are not a
clinical validation or regulatory claim.
