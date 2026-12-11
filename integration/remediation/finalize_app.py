"""Apply final presentation fixes to the explicitly authorized APP checkout."""
from pathlib import Path

root = Path('D:/Project/MedicalCare/medicalcare-client')
path = root / 'src/components/pages/AssistantToolsPanel.tsx'
text = path.read_text(encoding='utf-8')
old = '...(user.role !== "customer" ? [["clinical", "Hỗ trợ bác sĩ"]] : []),'
new = '...(tools.some((item) => item.group === "clinical") ? [["clinical", "Hỗ trợ bác sĩ"]] : []),'
if old not in text:
    raise RuntimeError('Clinical tab anchor changed')
text = text.replace(old, new)
text = text.replace('  name: "Tên",', '  name: "Tên",\n  academicTitle: "Học hàm",\n  academicDegree: "Học vị",\n  additionalImages: "Hình ảnh bổ sung",')
path.write_text(text, encoding='utf-8')
print('Clinical tab now follows server catalog; doctor fields have Vietnamese labels.')
