"""Export schema offline, without loading environment secrets or calling Core."""
import json
from pathlib import Path

from cryptography.fernet import Fernet

from medical_ai.agents.graph.workflow import ConversationWorkflow
from medical_ai.agents.memory.conversation_store import ConversationStore
from medical_ai.care_agent.api import create_app
from medical_ai.care_agent.backend import CoreClient

core = CoreClient("https://core.invalid")
store = ConversationStore(":memory:", Fernet.generate_key().decode())
try:
    schema = create_app(ConversationWorkflow(core, store)).openapi()
    Path(__file__).with_name("docs").joinpath("openapi.json").write_text(
        json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8"
    )
finally:
    core.close()
    store.close()
