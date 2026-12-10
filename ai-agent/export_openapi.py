"""Export schema offline, without loading environment secrets or calling Core."""
import json
from pathlib import Path

from cryptography.fernet import Fernet

from medical_ai.care_agent.api import create_app
from medical_ai.care_agent.backend import CoreClient
from medical_ai.care_agent.service import Supervisor
from medical_ai.care_agent.store import StateStore

core = CoreClient("https://core.invalid")
store = StateStore(":memory:", Fernet.generate_key().decode())
try:
    schema = create_app(Supervisor(core, store)).openapi()
    Path(__file__).with_name("docs").joinpath("openapi.json").write_text(
        json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8"
    )
finally:
    core.close()
    store.close()
