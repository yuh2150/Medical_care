"""Additive installation with exact anchors; never replace an existing new file."""
from pathlib import Path
import shutil

ROOT = Path(r"D:\Project\MedicalCare")
HERE = Path(__file__).resolve().parent
core = ROOT / "medicalcare-core/src/modules/assistant"
client = ROOT / "medicalcare-client/src/components/pages"
module = core / "assistant.module.ts"
page = client / "AIAssistantPage.tsx"
changes = [
    (module, "import { AssistantController } from './assistant.controller';",
     "import { AssistantAgentController } from './assistant-agent.controller';\nimport { AssistantController } from './assistant.controller';"),
    (module, "controllers: [AssistantController]", "controllers: [AssistantController, AssistantAgentController]"),
    (page, "import { AssistantToolsPanel } from './AssistantToolsPanel';",
     "import { CareAgentPanel } from './CareAgentPanel';\nimport { AssistantToolsPanel } from './AssistantToolsPanel';"),
    (page, "<AssistantToolsPanel />", "<CareAgentPanel />\n          <AssistantToolsPanel />"),
]
targets = [(HERE / "assistant-agent.controller.ts", core / "assistant-agent.controller.ts"),
           (HERE / "CareAgentPanel.tsx", client / "CareAgentPanel.tsx")]
for _, target in targets:
    if target.exists():
        raise SystemExit(f"Refusing to replace existing file: {target}")
updated = {}
for path, old, new in changes:
    text = updated.get(path, path.read_text(encoding="utf-8"))
    if text.count(old) != 1:
        raise SystemExit(f"Integration anchor changed: {path}: {old}")
    updated[path] = text.replace(old, new)
for path in updated:
    backup = HERE / (path.name + ".before")
    if backup.exists():
        raise SystemExit(f"Backup exists: {backup}")
    shutil.copyfile(path, backup)
for source, target in targets:
    shutil.copyfile(source, target)
for path, text in updated.items():
    path.write_text(text, encoding="utf-8", newline="\n")
print("Added Core gateway and FE panel; existing business logic preserved.")
