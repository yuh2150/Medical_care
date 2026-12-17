# SCIN label mapping audit and supplementation plan

Reviewed 2026-12-13. Planning and metadata audit only; no full training, image acquisition, threshold relaxation or cohort mutation.

## Finding

The previous phrase “5 classes have enough data” was too broad. Exactly five classes pass the current engineering filter: a unique leading SCIN dermatologist differential weight >=0.70, at least30 cases, and subsequent image/split integrity checks. This does not establish clinical sufficiency. Thirty cases is not a clinical sample-size standard.

SCIN contains5,033 case records,3,061 nonempty weighted label dictionaries and370 distinct weighted source labels. The source uses dermatologist differential diagnoses, not definitive encounter-confirmed diagnoses. A normalized differential weight is not a calibrated probability or the same as the original dermatologist confidence score.

Source: [official SCIN repository](https://github.com/google-research-datasets/scin) and [SCIN study](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2826506). Local CSV hashes are retained in the audit JSON.

## Actual per-class counts

All numbers below are source CASES, before image quality/deduplication. A case may appear in several differential columns. Unique-top counts reject equal-weight ties; counting every occurrence as a single hard label would fabricate certainty.

| Target | Appears anywhere in differential | Unique top, any weight | Unique top >=0.70 | Unique top >=0.50 |
|---|---:|---:|---:|---:|
| ACNE_VULGARIS | 98 | 45 | 18 | 43 |
| ROSACEA | 52 | 23 | 9 | 23 |
| ECZEMA | 1056 | 368 | 135 | 324 |
| ALLERGIC_CONTACT_DERMATITIS | 873 | 224 | 43 | 199 |
| IRRITANT_CONTACT_DERMATITIS | 249 | 34 | 11 | 33 |
| PSORIASIS | 308 | 65 | 19 | 55 |
| URTICARIA | 332 | 175 | 91 | 168 |
| SEBORRHEIC_DERMATITIS | 46 | 14 | 5 | 13 |
| FOLLICULITIS | 268 | 92 | 41 | 86 |
| TINEA | 206 | 60 | 14 | 55 |
| HERPES_ZOSTER | 142 | 45 | 19 | 45 |
| IMPETIGO | 121 | 26 | 7 | 23 |
| INSECT_BITE | 403 | 134 | 31 | 123 |
| VITILIGO | 6 | 2 | 1 | 2 |
| ALOPECIA_AREATA | 0 | 0 | 0 | 0 |

At >=0.70:5 classes exceed30 cases; at >=0.60:8; at >=0.50:10. These are sensitivity analyses, NOT newly validated cohorts or a reason to lower the production rule. At >=0.50 the previously missing ACNE_VULGARIS, IRRITANT_CONTACT_DERMATITIS, PSORIASIS, TINEA and HERPES_ZOSTER exceed30 before image checks. ROSACEA, SEBORRHEIC_DERMATITIS, IMPETIGO, VITILIGO and ALOPECIA_AREATA still do not.

The high-weight filter discards many potentially reviewable differentials. Overall exclusions:2,333 ambiguous/low-dominance dictionaries;1,972 empty dictionaries;284 unique high-weight diagnoses outside the target taxonomy. Only444 cases map to any target at0.70;341 belong to the five sufficiently numerous targets, and333 cases/703 images remain after image/duplicate/split processing.

## Mapping findings

- Exact source labels for the15-target policy were audited. No spelling/case alias omission explains the missing ten classes. The0.70 threshold is the main count bottleneck for several conditions; true source scarcity remains for others.
- `Acne` -> `ACNE_VULGARIS` is the existing research taxonomy assumption, not proof of a confirmed subtype. This should receive clinician approval. Case differences in the Alopecia Areata alias do not recover any source case.
- No `Alopecia Areata` label occurs in the weighted labels or original dermatologist label-name inventory. Frontal fibrosing alopecia and traction alopecia must not be relabeled as alopecia areata.
- Do not map `Tinea Versicolor` to dermatophyte `TINEA`; do not map herpes simplex to herpes zoster; do not map generic contact dermatitis to either allergic or irritant subtype.
- Broader eczema/dermatitis labels and disease subtypes are taxonomy-review candidates, not safe automatic aliases. Eczema overlaps contact-dermatitis concepts, so defining mutually exclusive15-class labels requires an explicit clinical rule.
- The two alternatives “accept every differential” and “resolve equal-weight ties alphabetically” are not valid hard-label recovery strategies. Soft/multilabel objectives would change the task and require their own validation; they are not introduced here.

## Recover SCIN labels before importing external images

Created an actual private review queue: **1125 case-target candidates / 937 distinct cases**. This is review capacity, not accepted new labels. Cases can appear in multiple candidate classes.

| Missing target | Current >=0.70 cases | SCIN candidates awaiting review | Immediate action |
|---|---:|---:|---|
| ACNE_VULGARIS | 18 | 80 | Review original images, context and full differential |
| ROSACEA | 9 | 43 | Review original images, context and full differential |
| IRRITANT_CONTACT_DERMATITIS | 11 | 238 | Review original images, context and full differential |
| PSORIASIS | 19 | 289 | Review original images, context and full differential |
| SEBORRHEIC_DERMATITIS | 5 | 41 | Review original images, context and full differential |
| TINEA | 14 | 192 | Review original images, context and full differential |
| HERPES_ZOSTER | 19 | 123 | Review original images, context and full differential |
| IMPETIGO | 7 | 114 | Review original images, context and full differential |
| VITILIGO | 1 | 5 | External data required |
| ALOPECIA_AREATA | 0 | 0 | External data required |

A dermatologist reviews source images and case context; ambiguous/contact-subtype cases require independent adjudication. Store the original differential, accepted canonical label, label certainty, reviewer identity, timestamp, reason and taxonomy version. Rejected/undetermined cases stay excluded. Do not auto-approve this queue or use model predictions as ground truth.

## Supplementation sources inspected

Only the Fitzpatrick public annotation CSV was downloaded; no external patient images were acquired, no access forms submitted and no license purchased.

### Fitzpatrick17k / cleaned annotations

The official [annotation CSV](https://github.com/mattgroh/fitzpatrick17k/blob/main/fitzpatrick17k.csv) has16,577 image rows. Exact relevant rows counted locally: acne vulgaris335, rosacea102, psoriasis653, seborrheic dermatitis126 and vitiligo166. These are image rows, not verified independent patients or usable image counts. A further183 generic `acne` rows are NOT included in the exact acne-vulgaris count. Six target matches including allergic-contact dermatitis exist, but it cannot supply all fifteen classes.

The [official README](https://github.com/mattgroh/fitzpatrick17k) states CC BY-NC-SA3.0 and identifies Atlas Dermatologico/DermaAmin as original sources. Broken links and original-image permission need checking before acquisition. No blanket commercial clearance is inferred. Prefer the [published cleaning annotations](https://www.sfu.ca/~kabhishe/SkinDatasetsCritique/); an [independent quality audit](https://www.nature.com/articles/s41597-025-04382-5) reports duplicates and inconsistent labels. Cleaned metadata does not prove patient independence or remove the need for cross-source deduplication.

### SkinDisNet v2

[Publisher record](https://data.mendeley.com/datasets/yj3md44hxg/2), DOI10.17632/yj3md44hxg.2, CC BY-NC4.0. Describes1,710 preprocessed images from416 patients, with patient/image metadata and six categories. Relevant candidates: seborrheic dermatitis and tinea corporis (subtype mapping requires taxonomy approval). Generic Contact Dermatitis cannot distinguish ACD from ICD. The11,970 augmented files must not be counted as new patients; prefer original/preprocessed images and group by patient before any new augmentation. Per-class independent counts, contents and original-image lineage are NOT yet verified locally. Research-only candidate under the stated license; not cleared for commercial deployment.

### SkinDis-India v2

[Publisher record](https://data.mendeley.com/datasets/r7kdbj2wym/2), DOI10.17632/r7kdbj2wym.2, CC BY4.0. Candidate for psoriasis/vitiligo. The title explicitly describes augmented data. Original unique images, parent-image lineage, patient grouping and clinical diagnosis provenance must be established; published/augmented totals are not accepted as independent-case evidence. Counts are currently unverified.

### Licensed clinical imagery / clinic collection

[DermNet AI dataset](https://dermnetnz.org/dermatology-image-dataset) is a paid clinical-photo collection, separate from its website photos. Obtain a class inventory and explicit permitted train/test/deployment usage before selecting it; coverage/counts for each target are NOT confirmed. [Free website image terms](https://dermnetnz.org/image-licence) prohibit AI training/testing use, so scraping the public pages is not an acquisition plan.

For unresolved ICD, zoster, impetigo and especially alopecia areata, the defensible route is licensed exact-diagnosis inventory or consented clinical collection with confirmed labels, stable patient/case IDs and intended-use permission. No verified freely downloadable sufficient independent-case cohort for these targets was established in this review. No contact message was sent.

### Sources held out of the proposed training pool

- Generic DermNet/Kaggle disease folders merge acne with rosacea, allergic with irritant dermatitis, or tinea with candidiasis; folder membership is insufficient to recover individual diagnoses or original rights.
- [A9,548-image mixed collection](https://data.mendeley.com/datasets/3hckgznc67/1) includes acne/vitiligo but cites online/hospital sources and nail psoriasis. Rights, patients and originals are unclear; nail psoriasis is not a direct substitute for ordinary skin-photo psoriasis. Keep quarantined pending provenance review.
- [PAD-UFES-20](https://doi.org/10.17632/zr7vgbcyr2.1) targets different lesion/cancer categories; it is not an answer to the missing inflammatory-class labels. No retired dermoscopy dataset is reintroduced.
- [DDI](https://ddi-dataset.github.io/) has its own research-use agreement and biopsy-selected population; it is not verified as a source of the ten missing-class counts. Consider separately only for an approved external robustness/OOD protocol.

## Per-target acquisition plan

| Missing target | Prioritized route | Remaining acceptance condition |
|---|---|---|
| ACNE_VULGARIS | SCIN review; Fitzpatrick exact acne-vulgaris subset | Confirm subtype, independent cases, source rights and deduplication |
| ROSACEA | SCIN review; Fitzpatrick rosacea | Review severity/variants and independent patient groups |
| IRRITANT_CONTACT_DERMATITIS | SCIN review; licensed/consented clinic data | Explicit irritant diagnosis; never split generic contact dermatitis by guess |
| PSORIASIS | SCIN review; Fitzpatrick; SkinDis-India originals | Review subtype/site and identify augmented parents |
| SEBORRHEIC_DERMATITIS | SCIN review; SkinDisNet; Fitzpatrick | Verify patient IDs and remove duplicates/watermark shortcuts |
| TINEA | SCIN review; SkinDisNet tinea-corporis subset | Approve dermatophyte taxonomy; exclude versicolor/candidiasis |
| HERPES_ZOSTER | SCIN review; licensed/consented clinic data | Explicit zoster diagnosis; exclude simplex |
| IMPETIGO | SCIN review; licensed/consented clinic data | Resolve competing bacterial/inflammatory diagnoses |
| VITILIGO | SkinDis-India originals; Fitzpatrick; clinic | SCIN has only6 possible cases; establish original independent photos |
| ALOPECIA_AREATA | Licensed exact AA imagery or consented clinic cohort | No SCIN recovery; confirm AA, active presentation and patient grouping |

## Ordered pre-training checklist

1. Keep current mapping/0.70 filter and frozen333-case cohort unchanged. Finish clinician taxonomy review and SCIN review queue. Do not run full training just because a threshold sensitivity table has more classes.
2. Obtain source-specific rights/access receipts and originals/patient manifests for the selected candidates. Do not treat download availability, a Kaggle license tag, or publisher descriptions as completed image verification.
3. Build a versioned multi-source manifest with source/version/license receipt, original record, patient/case/origin-image IDs, confirmed label, review status and byte/pixel hashes. Missing patient IDs must remain explicitly unknown.
4. Deduplicate globally across all sources, including resized/cropped copies, augmented parents and source-atlas overlaps. Quarantine conflicting labels and uncertain duplicate groups for review. Existing dHash is a heuristic and needs stronger/manual verification for edited cross-source atlas images.
5. Freeze patient/case/duplicate-connected groups BEFORE augmentation into train/validation/calibration/test. Preserve a source-external evaluation cohort; test source/generalization and subgroup effects. Additional sources only for certain classes can create class-vs-source shortcuts.
6. Set research sample targets and a class-wise learning-curve/uncertainty plan. Suggested collection goal150–200 independent cases/class is a planning target, not a clinical standard. Thirty total cases yields only about3 calibration and3 test cases/class under60/20/10/10; it is not adequate proof for a clinical release.
7. Re-run integrity/split checks, bounded CPU/GPU pipeline checks, then deliberate full research training from a fresh generic ImageNet initialization. Unsupported classes remain UNKNOWN/review-only; never synthesize/duplicate rare samples to claim enough independent cases. Final clinical/OOD gates remain unchanged.

No actual image/patient eligibility is asserted for external datasets. There is no completed15-class training dataset yet.

## Reproduce and inspect evidence

```powershell
$env:PYTHONPATH='src'
python -m medical_ai.ml.skin.cli inspect --output .cache/scin-label-review/scin-label-audit.json
python -m pytest tests/ml/test_scin_label_audit.py tests/ml/test_scin_pipeline.py -q
```

- Production audit implementation: `src/medical_ai/ml/skin/data.py::inspect`; existing prepare/train behavior and taxonomy were not relaxed.
- Aggregate evidence: `.cache/scin-label-review/scin-label-audit.json` and `supplementation-audit.json`.
- Private review queue: `.cache/scin-label-review/scin-review-queue.csv` (no new approved labels).
- Tests:19 passed,2 ONNX deprecation warnings; local Windows pyreadline cleanup emitted an ignored handle warning after test completion. Ruff passed.
- Existing manifest SHA unchanged: `5faa99b39b59865083f0f5a05c89c9d9817a94a43d5b6c9ca38c0248fa664f9e`.
- Fitzpatrick metadata SHA: `851dfaabf1791c2a8b1c2957619f3e0673cf0002f4ce924a5c02d185c7d4a1cd`; exact counts are metadata-only.

No full training, holdout model evaluation, new threshold approval, frontend change or clinical promotion was performed.
