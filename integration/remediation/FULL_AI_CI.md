# Full AI image và CI/CD — 11/12/2026

Full API CPU image đã build thật trên Docker Linux/Python 3.12. Image này chứa API đầy đủ và dependency inference/RAG/KG; không đóng gói checkpoint, dataset, secret hoặc artifact clinical. Đã push các nhánh review lên GitHub theo chấp thuận của người dùng; chưa publish registry hoặc deploy.

## Build và kiểm thử

```powershell
uv lock --check
python scripts/export_cpu_requirements.py --check
docker build -f infrastructure/docker/fastapi.Dockerfile --target ci -t medicalcare-full-ai-tests:ci .
python scripts/check_full_ai_ci.py
docker build -f infrastructure/docker/fastapi.Dockerfile --target final -t medicalcare-full-ai:ci .
python scripts/smoke_full_ai_image.py --image medicalcare-full-ai:ci --output integration/remediation/evidence/full-ai-image-results.json
python scripts/check_delivery.py
```

- Runtime image: `sha256:f5cc062dfec530c7f1dfdb835b98149a7c11d1e739fd4d2f6c6386824e9b76ab`, 3.060.233.568 byte, user `api` (UID 10001).
- CI image: `sha256:f60f74f0deb69ef70c952fa3f348e3476a25b7cad435fbf3da6614924011e8f0`.
- Torch `2.14.0+cpu`, torchvision `0.29.0+cpu`; không CUDA. Phiên bản ứng dụng/hash xuất từ `uv.lock`, wheel CPU chính thức ghim SHA256, pip check pass. NeMo Guardrails đổi duy nhất từ 0.12.0 (không hỗ trợ Python 3.12) sang 0.13.0; không đổi model weight.
- Các lệnh lint, compile/import và pytest trong workflow đã chạy nguyên lệnh trên Linux với `--network none`: **532 pass, 10 skip**, 0 fail. Skip hiện có liên quan PostgreSQL/checkpointer hoặc Helm CLI; Helm được kiểm tra riêng bằng container. Chưa chạy PostgreSQL integration job trên GitHub.
- CI ViT dùng checkpoint khởi tạo ngẫu nhiên, đủ kiến trúc ViT base, sinh trong pytest temp; có real forward/Grad-CAM và strict loader. Không optimizer, không training hay download. Fixture này không phải model được duyệt và không phải bằng chứng clinical.
- Chế độ checkpoint/dataset audited vẫn có: đặt `MEDICALCARE_TEST_AUDITED_ASSETS=true`, chạy hai file `tests/ml/test_ai06_trustworthy_vision.py` và `tests/ml/test_ai07_reliability.py` với artifact cục bộ có sẵn. **15 pass** trên host; leakage train/val 374 nhóm vẫn bị chặn. Không có thay đổi artifact. Log trong `.cache/audited-assets-ci-check.log`; host có warning pyreadline khi đóng console, pytest exit 0.
- Smoke boot image thật, network none, credential tạm: live/metrics pass; inference không auth bị từ chối; legacy train 410; internal train/promote 503; thiếu model approved thì readiness 503. Container smoke đã xóa sau test.
- Actionlint và Helm staging/prod lint/render/negative missing-secret pass; không gửi cluster request. Đây là kiểm tra cấu hình CD, chưa phải nghiệm thu deploy CD.

[Linux evidence](evidence/full-ai-linux-ci-results.json), [runtime evidence](evidence/full-ai-image-results.json), [delivery evidence](evidence/delivery-results.json).

## GitHub Actions đã xanh

Người dùng đã chấp thuận công khai source và push ba nhánh review. Không cần sửa lỗi CI sau push; toàn bộ job của ba workflow đã thành công:

| Repo / commit | Nhánh | Workflow |
|---|---|---|
| AI `8a40dd5` | `codex/full-ai-ci-20261211` | [CI success](https://github.com/yuh2150/Medical_care/actions/runs/48743807050) |
| Core `c2179d6` | `codex/assistant-ci-20261211` | [Application CI success](https://github.com/yuh2150/medicalcare-core/actions/runs/48743822205) |
| Client `303916b` | `codex/assistant-ci-20261211` | [Application CI success](https://github.com/yuh2150/medicalcare-client/actions/runs/48743827182) |

AI: delivery-contracts, Airflow Python 3.12 build/smoke DAG, Full AI CI image, lint/import, **532 pass / 10 skip**, runtime build/boot/auth/guard smoke, Care image build đều pass trên hosted runner. Smoke artifact đã tải về và xác minh. Core: **72 unit + 32 E2E**; Client: **44 test**; cả hai typecheck/lint/build pass.

[Hosted CI evidence](evidence/github-ci-results.json), [hosted Full AI smoke artifact](evidence/github-full-ai-smoke-results.json). Image ID hosted khác local vì build độc lập; không publish registry. Không merge main/master, tạo tag, thay deploy flag/secret/protection, training hoặc deploy. CD không được kích hoạt trên các nhánh review; chưa chứng nhận deployment hoặc environment protection từ xa.

Các cập nhật báo cáo/bằng chứng sau CI được lưu cục bộ, chưa push thêm; các commit trong bảng là đúng source đã được GitHub kiểm thử.

Training, clinical chưa duyệt và model release operations tiếp tục tắt; dự án vẫn còn các điều kiện model/data/clinical và HA/DR chưa hoàn tất trong [báo cáo tổng](REPORT.md).
