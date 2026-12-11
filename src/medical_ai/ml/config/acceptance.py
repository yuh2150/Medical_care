"""Versioned release thresholds shared by evaluation entry points."""
import hashlib
import json
from pathlib import Path

ACCEPTANCE_PATH = Path(__file__).resolve().parents[4] / 'configs/skin_v2_acceptance.json'


def load_acceptance():
    content = ACCEPTANCE_PATH.read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()
