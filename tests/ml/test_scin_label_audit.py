import json

import pandas as pd

from medical_ai.ml.skin.data import inspect


def test_audit_separates_differentials_ties_thresholds_and_invalid_weights(tmp_path):
    labels = [
        "{'Acne': 0.8, 'Other': 0.2}",
        "{'Acne': 0.5, 'Other': 0.5}",
        "{'Psoriasis': 0.6, 'Other': 0.4}",
        "{'HAIR_LOSS': 1.0}",
        "{}",
        "{'Acne': 2.0}",
        "{'Tinea Versicolor': 1.0}",
        "{'Irritant Contact Dermatitis': 0.5, 'Allergic Contact Dermatitis': 0.5}",
    ]
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        [{"case_id": str(i), **{f"image_{n}_path": "" for n in (1, 2, 3)}} for i in range(len(labels))]
    ).to_csv(source / "scin_cases.csv", index=False)
    pd.DataFrame({"case_id": list(map(str, range(len(labels)))), "weighted_skin_condition_label": labels}).to_csv(
        source / "scin_labels.csv", index=False
    )
    (source / "LICENSE").write_text("Synthetic metadata fixture; no patient images")
    output = tmp_path / "audit.json"
    result = inspect(source, output, minimum_cases=1)
    classes = {item["class"]: item for item in result["classes"]}
    acne = classes["ACNE_VULGARIS"]
    assert acne["differential_cases"] == 2
    assert acne["primary_cases"] == acne["eligible_label_cases"] == acne["tied_top_cases"] == 1
    assert result["source_label_inventory"]["Acne"]["strong_weight_cases"] == 1
    assert classes["PSORIASIS"]["unique_top_at_threshold"]["0.6"] == 1
    assert classes["PSORIASIS"]["eligible_label_cases"] == 0
    assert result["threshold_sensitivity"]["0.7"]["eligible_classes"] == ["ACNE_VULGARIS"]
    assert result["threshold_sensitivity"]["0.6"]["eligible_classes"] == ["ACNE_VULGARIS", "PSORIASIS"]
    assert classes["IRRITANT_CONTACT_DERMATITIS"]["eligible_label_cases"] == 0
    assert classes["TINEA"]["differential_cases"] == classes["ALOPECIA_AREATA"]["differential_cases"] == 0
    assert result["label_exclusions"]["invalid_weight_sum"] == 1
    assert json.loads(output.read_text())["scope"] == "METADATA_ONLY_NOT_IMAGE_VALIDATION"
