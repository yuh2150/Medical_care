from pathlib import Path
import shutil

root = Path(r"D:\Project\MedicalCare")
here = Path(__file__).resolve().parent
target = root / "medicalcare-core/src/modules/assistant/assistant-agent.controller.spec.ts"
if target.exists():
    raise SystemExit("Refusing to replace existing test")
shutil.copyfile(here / target.name, target)
path = root / "medicalcare-client/test/assistant-tools.test.tsx"
original = path.read_text(encoding="utf-8")
if original.count('.onPost("/assistant/run")') != 2:
    raise SystemExit("Test anchors changed")
updated = original.replace('.onPost("/assistant/run")', '.onPost("/assistant/agent/chat")')
updated = updated.replace('expect(sent.symptoms.chestPain)', 'expect(sent.action.arguments.symptoms.chestPain)')
updated = updated.replace('expect(sent.symptoms)', 'expect(sent.action.arguments.symptoms)')
updated = updated.replace('expect(sent).not.toHaveProperty("patientId")', 'expect(sent.action.arguments).not.toHaveProperty("patientId")')
updated += '''
it("stages a write and sends only its immutable confirmation ID after a second click", async () => {
  mock.onPost("/assistant/agent/chat").reply(201, envelope({
    message: "Review selected action", requires_confirmation: true, confirmation_id: "opaque-id",
  }));
  mock.onPost("/assistant/agent/confirm").reply(201, envelope({ message: "Recorded by Core" }));
  render(<AssistantToolsPanel />);
  await screen.findByRole("option", { name: "Tìm bác sĩ theo chuyên khoa" });
  fireEvent.click(screen.getByRole("button", { name: "Kiểm tra sức khỏe" }));
  fireEvent.change(screen.getByLabelText("Triệu chứng đang gặp"), { target: { value: "Ho nhẹ" } });
  fireEvent.click(screen.getByRole("button", { name: "Ghi nhận triệu chứng" }));
  const confirm = await screen.findByRole("button", { name: "Xác nhận thực hiện thông tin ở trên" });
  expect(mock.history.post).toHaveLength(1);
  fireEvent.click(confirm);
  await screen.findByText("Recorded by Core");
  expect(JSON.parse(mock.history.post[1].data)).toEqual({ confirmation_id: "opaque-id", confirmed: true });
});
'''
(here / "assistant-tools.test.tsx.before").write_text(original, encoding="utf-8")
path.write_text(updated, encoding="utf-8", newline="\n")
print("Updated tests for new gateway contract and immutable confirmation.")
