"""Explicit dermatologist-label mapping. Broad self-reported categories are never targets."""

import ast
import math

LABEL_ALIASES = {
    "ACNE_VULGARIS": ("Acne", "Acne vulgaris"),
    "ROSACEA": ("Rosacea",),
    "ECZEMA": ("Eczema",),
    "ALLERGIC_CONTACT_DERMATITIS": ("Allergic Contact Dermatitis",),
    "IRRITANT_CONTACT_DERMATITIS": ("Irritant Contact Dermatitis",),
    "PSORIASIS": ("Psoriasis",),
    "URTICARIA": ("Urticaria",),
    "SEBORRHEIC_DERMATITIS": ("Seborrheic Dermatitis",),
    "FOLLICULITIS": ("Folliculitis",),
    "TINEA": ("Tinea",),
    "HERPES_ZOSTER": ("Herpes Zoster",),
    "IMPETIGO": ("Impetigo",),
    "INSECT_BITE": ("Insect Bite",),
    "VITILIGO": ("Vitiligo",),
    "ALOPECIA_AREATA": ("Alopecia Areata", "Alopecia areata"),
}
TARGETS = tuple(LABEL_ALIASES)
ALIASES = {name.casefold(): target for target, names in LABEL_ALIASES.items() for name in names}

SKIN22_CLASSES = (
    "Acne",
    "Actinic_Keratosis",
    "Benign_tumors",
    "Bullous",
    "Candidiasis",
    "DrugEruption",
    "Eczema",
    "Infestations_Bites",
    "Lichen",
    "Lupus",
    "Moles",
    "Psoriasis",
    "Rosacea",
    "Seborrh_Keratoses",
    "SkinCancer",
    "Sun_Sunlight_Damage",
    "Tinea",
    "Unknown_Normal",
    "Vascular_Tumors",
    "Vasculitis",
    "Vitiligo",
    "Warts",
)
SKIN22_VI = (
    "Mụn trứng cá",
    "Dày sừng ánh sáng",
    "U lành tính",
    "Nhóm bệnh bóng nước",
    "Nhiễm Candida",
    "Phát ban do thuốc",
    "Chàm",
    "Nhiễm ký sinh trùng hoặc vết cắn",
    "Nhóm bệnh lichen",
    "Lupus",
    "Nốt ruồi",
    "Vảy nến",
    "Trứng cá đỏ",
    "Dày sừng tiết bã",
    "Nhóm ung thư da",
    "Tổn thương do ánh nắng",
    "Nấm da",
    "Không xác định hoặc bình thường theo nhãn nguồn",
    "U mạch máu",
    "Viêm mạch",
    "Bạch biến",
    "Mụn cóc",
)


def skin22_mapping():
    return [
        {
            "class_id": i,
            "label": label,
            "name_en": {
                "DrugEruption": "Drug eruption",
                "SkinCancer": "Skin cancer",
                "Seborrh_Keratoses": "Seborrheic keratoses",
                "Sun_Sunlight_Damage": "Sun/sunlight damage",
                "Infestations_Bites": "Infestations/bites",
                "Unknown_Normal": "Unknown/normal",
            }.get(label, label.replace("_", " ")),
            "name_vi": SKIN22_VI[i],
        }
        for i, label in enumerate(SKIN22_CLASSES)
    ]


PASSION_CLASSES = ("ECZEMA", "FUNGAL", "SCABIES", "OTHERS")
PASSION_MAPPING = {name.title(): name for name in PASSION_CLASSES}


def validate_taxonomy(labels: list[str], dataset: str = "SCIN") -> None:
    """Explicit dataset-bound labels; extensions require reviewed provenance, not fixed class counts."""
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("Taxonomy needs unique class labels")
    if dataset == "PASSION" and tuple(labels) != PASSION_CLASSES:
        raise ValueError("PASSION uses exactly its official four groups; Impetiginized is separate")
    if dataset == "SKIN22" and tuple(labels) != SKIN22_CLASSES:
        raise ValueError("SKIN22 requires the original ordered 22-class mapping")
    if dataset == "SCIN" and not set(labels).issubset(TARGETS):
        raise ValueError("Unsupported SCIN taxonomy")
    if dataset not in {"SCIN", "PASSION", "DermaCon-IN", "SkinDisNet", "SKIN22"}:
        raise ValueError("Dataset taxonomy not approved")


def weighted_label(cell: str, minimum: float = 0.7) -> tuple[str | None, str]:
    try:
        weights = ast.literal_eval(cell)
        if not isinstance(weights, dict) or not weights:
            return None, "missing_label"
        if any(
            not isinstance(k, str)
            or isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v < 0
            for k, v in weights.items()
        ):
            return None, "invalid_label"
        if not 0.95 <= sum(weights.values()) <= 1.05:
            return None, "invalid_weight_sum"
        ranked = sorted(weights.items(), key=lambda x: (-x[1], x[0]))
        if ranked[0][1] < minimum or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
            return None, "ambiguous_label"
        mapped = ALIASES.get(ranked[0][0].casefold())
        return mapped, "accepted" if mapped else "outside_taxonomy"
    except (ValueError, SyntaxError, TypeError):
        return None, "invalid_label"
