"""Read the existing persisted conversation format without changing state or retention."""


def messages(history: dict) -> list[dict]:
    return [item for turn in history.get("turns", []) for item in turn]


def emergency_active(history: dict) -> bool:
    return any(item["status"] == "emergency" for item in history["responses"])
