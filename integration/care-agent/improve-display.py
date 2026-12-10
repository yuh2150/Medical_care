from pathlib import Path

root = Path(r"D:\Project\MedicalCare\medicalcare-client\src\components\pages")
tools = root / "AssistantToolsPanel.tsx"
panel = root / "CareAgentPanel.tsx"
text = tools.read_text(encoding="utf-8")
if text.count('function Result({ value }: { value: unknown })') != 1:
    raise SystemExit("Renderer anchor changed")
text = text.replace('function Result({ value }: { value: unknown })',
                    'export function Result({ value }: { value: unknown })')
text = text.replace('  "request_id",', '  "conversation_id",\n  "message_id",\n  "confirmation_id",\n  "request_id",')
text = text.replace('  answer: "Phản hồi",', '''  answer: "Phản hồi",
  structured_data: "Thông tin chi tiết",
  action: "Thao tác chờ xác nhận",
  arguments: "Thông tin đã chọn",
  tool: "Thao tác",
  requires_confirmation: "Cần xác nhận",
  requires_human_review: "Cần bác sĩ kiểm duyệt",
  expires_in_seconds: "Hiệu lực xác nhận (giây)",
  suggested_actions: "Chức năng gợi ý",
  agent: "Trợ lý phụ trách",
  intent: "Nhu cầu",
  errors: "Lỗi",''')
panel_text = panel.read_text(encoding="utf-8")
panel_text = panel_text.replace("import { useState } from 'react';", "import { useState } from 'react';\nimport { Result } from './AssistantToolsPanel';")
old = '<pre className="overflow-auto whitespace-pre-wrap text-sm">{JSON.stringify(response.structured_data, null, 2)}</pre>'
if panel_text.count(old) != 1:
    raise SystemExit("Panel display anchor changed")
panel_text = panel_text.replace(old, '<Result value={response.structured_data} />')
tools.write_text(text, encoding="utf-8", newline="\n")
panel.write_text(panel_text, encoding="utf-8", newline="\n")
print("Reused existing result renderer and hid orchestration identifiers.")
