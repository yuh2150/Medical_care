# Review of the proposed eight SCIN categories

Reviewed 2026-12-13. Read-only metadata analysis; no taxonomy change or training.

The eight codes match a subset of `related_category` in `scin_cases.csv`. This is a
**user-reported category**, not the dermatologist differential diagnosis in
`scin_labels.csv`. The [official SCIN schema](https://github.com/google-research-datasets/scin/blob/main/dataset_schema.md)
also lists `OTHER_ISSUE_DESCRIPTION`; values may be missing.

| Category | Distinct cases | Declared image paths |
|---|---:|---:|
| ACNE | 74 | 162 |
| GROWTH_OR_MOLE | 45 | 101 |
| HAIR_LOSS | 11 | 19 |
| LOOKS_HEALTHY | 290 | 588 |
| NAIL_PROBLEM | 20 | 42 |
| OTHER_HAIR_PROBLEM | 12 | 24 |
| PIGMENTARY_PROBLEM | 37 | 87 |
| RASH | 2,876 | 6,171 |
| **Selected total** | **3,365** | **7,194** |

Source total:5,033 distinct cases. Excluded from the proposed eight codes:1,254
missing categories and414 `OTHER_ISSUE_DESCRIPTION` cases. Paths are metadata entries,
not downloaded/quality-validated unique images. Case counts are not verified independent
patient counts.

## What the descriptions do and do not establish

- Descriptions such as acne/rosacea, alopecia and fungal nail disease are examples of
  potential diagnoses, not a verified one-to-one medical mapping in this field.
- `HAIR_LOSS` does not supply11 confirmed alopecia-areata cases. Only2 of these11 cases
  have a nonempty dermatologist differential, with leading labels other than alopecia areata.
- `LOOKS_HEALTHY` is not a clinically confirmed healthy control label.162 of its290 cases
  have nonempty dermatologist differentials. Among leading differential labels, including
  ties, are allergic contact dermatitis27, eczema24 and insect bite22. These differential
  labels are not definitive diagnoses either, but demonstrate why self-report cannot be
  treated as a medical all-clear.
- In the74 self-reported `ACNE` cases,49 have nonempty dermatologist differentials;
  Acne leads in9 cases including ties, while other leading labels also occur. Do not
  assume the category confirms acne vulgaris or rosacea.
- An empty dermatologist differential does not prove healthy skin: missing/ungradable
  annotations can have multiple reasons.

## Feasibility

The eight codes define a different task: broad self-reported complaint grouping rather
than classification of15 specific disease targets. They could inform a research routing
task after label review, but cannot support the same disease-specific claims.

Switching to eight codes does not remove scarcity. Under the existing engineering floor
of30 cases, only five categories exceed the floor: ACNE, GROWTH_OR_MOLE, LOOKS_HEALTHY,
PIGMENTARY_PROBLEM and RASH. HAIR_LOSS11, OTHER_HAIR_PROBLEM12 and NAIL_PROBLEM20 remain
below it, even before image/duplicate/split checks. The dermatologist-weight threshold0.70
does not apply to this separate self-reported categorical field.

RASH accounts for85.47% of the3,365 selected cases. This is a class-distribution statistic,
not a measured model accuracy. A future evaluation must report class-wise recall/F1,
macro metrics and confusion matrices, with all source case views and duplicate groups
kept in one split. Augmentation and oversampling do not create independent cases.

If this task is chosen, first define clinician-reviewed complaint groups, establish
healthy controls independently, supplement the three rare categories, and freeze a new
versioned dataset and artifact class order. Do not relabel the existing15-disease
checkpoint or simply change `num_classes` on it. The Agent must still abstain on uncertainty
and must not use `LOOKS_HEALTHY` to rule out disease.

Evidence: `.cache/scin-label-review/eight-category-audit.json`, generated directly from
the existing CSVs with a one-to-one case-ID merge. All5,033 case IDs were unique. No
frontend/runtime/model code changed, no full training ran, and the current disease taxonomy
was retained.
