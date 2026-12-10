"""Connect the existing structured tool panel to immutable server-side confirmation."""
from pathlib import Path

path = Path(r"D:\Project\MedicalCare\medicalcare-client\src\components\pages\AssistantToolsPanel.tsx")
original = path.read_text(encoding="utf-8")
old = '''      const data: unknown = (await apiClient.post("/assistant/run", payload))
        .data;
      setResult(data);'''
new = '''      delete payload.confirmed;
      const { tool: selectedTool, ...arguments_ } = payload;
      const data: unknown = (await apiClient.post("/assistant/agent/chat", {
        message: LABELS[tool],
        action: { tool: selectedTool, arguments: arguments_ },
      })).data;
      setResult(data);'''
anchor = '''          <Result value={result} />'''
replacement = '''          <Result value={result} />
          {isRecord(result) && result.requires_confirmation === true &&
            typeof result.confirmation_id === "string" && (
            <button type="button" disabled={busy} className="mt-3 rounded bg-blue-700 px-4 py-2 text-white"
              onClick={async () => {
                setBusy(true); setError("");
                const confirmationId = result.confirmation_id;
                // Remove the button before sending: an unknown outcome must be reconciled in Core.
                setResult({ ...result, requires_confirmation: false });
                try {
                  const response: unknown = (await apiClient.post("/assistant/agent/confirm", {
                    confirmation_id: confirmationId, confirmed: true,
                  })).data;
                  setResult(response); await loadLists();
                } catch (err) { setError(errorMessage(err)); }
                finally { setBusy(false); }
              }}>Xác nhận thực hiện thông tin ở trên</button>
          )}'''
if original.count(old) != 1 or original.count(anchor) != 1:
    raise SystemExit("Tool panel changed; no files modified")
backup = Path(__file__).with_name("AssistantToolsPanel.tsx.before")
if backup.exists():
    raise SystemExit("Backup exists; refusing to overwrite")
backup.write_text(original, encoding="utf-8")
path.write_text(original.replace(old, new).replace(anchor, replacement), encoding="utf-8", newline="\n")
print("Connected existing tool panel to staged confirmation workflow.")
