"""Copy sanitized test evidence and add a dated audit addendum; never copy credentials."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
evidence = root / 'integration/remediation/evidence'
evidence.mkdir(exist_ok=True)
for name in ('e2e-results.json', 'browser-results.json', 'recovery-results.json'):
    source = json.loads((root / '.cache/care-staging' / name).read_text(encoding='utf-8'))
    # Only purpose-built, credential-free result schemas; no fixtures/session/runtime env files.
    if any(term in json.dumps(source).lower() for term in ('password', 'bearer ', 'access_token', 'private key')):
        raise RuntimeError('Unsafe evidence content')
    (evidence / name).write_text(json.dumps(source, indent=2, ensure_ascii=False), encoding='utf-8')
target = Path('D:/Project/MedicalCare')
report = (root / 'integration/remediation/REPORT.md').read_text(encoding='utf-8')
(target / 'P0_P1_REMEDIATION_REPORT.md').write_text(report.replace(
    '(FULL_AI_CI.md)', '(D:/HOCTAP8/Medical_care/integration/remediation/FULL_AI_CI.md)').replace(
    '(evidence/', '(D:/HOCTAP8/Medical_care/integration/remediation/evidence/').replace(
    '(../../ai-agent/', '(D:/HOCTAP8/Medical_care/ai-agent/').replace(
    '(../../airflow/', '(D:/HOCTAP8/Medical_care/airflow/').replace(
    '(../rag_staging/', '(D:/HOCTAP8/Medical_care/integration/rag_staging/').replace(
    '(../../.cache/', '(D:/HOCTAP8/Medical_care/.cache/'), encoding='utf-8')
audit = target / 'PROJECT_OVERVIEW_REPORT.md'
text = audit.read_text(encoding='utf-8')
marker = '> Cập nhật khắc phục 10/12/2026:'
if marker not in text:
    audit.write_text(marker + ' đã nối và nghiệm thu staging cục bộ FE/Core/AI; xem '
        '[báo cáo P0/P1](P0_P1_REMEDIATION_REPORT.md). Các phát hiện bên dưới là snapshot audit trước bản sửa; '
        'clinical/model/data gate chưa duyệt vẫn bị chặn, không train lại và không deploy production.\n\n' + text,
        encoding='utf-8')
print('Published sanitized evidence and dated remediation addendum.')
