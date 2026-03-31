## Tổng quan

Tài liệu này tóm tắt đánh giá phần `data ingestion` hiện tại trong repository và đưa ra các đề xuất cải tiến cùng ưu/nhược điểm. Nội dung bằng tiếng Việt để tiện tham khảo nhanh.

## Hiện trạng (tóm tắt)

- File chính xử lý ingestion: `src/components/data_ingestion.py`.
- Chức năng chính: tải dataset từ Kaggle (kho `kmader/skin-cancer-mnist-ham10000`), giải nén, kiểm tra cấu trúc, lưu file trạng thái (JSON), trả về một artifact.
- Một số file entity nằm ở `src/entity/` (`config_entity.py`, `artifact_entity.py`) nhưng cả hai hiện tại đều định nghĩa `DataIngestionConfig` (trùng lặp) và không định nghĩa `DataIngestionArtifact` như `data_ingestion.py` kỳ vọng.
- Trong `data_ingestion.py` có import từ `ImageClassification.entity...` (không khớp với cấu trúc package `src/entity` trong repository) — đây là lỗi/không nhất quán về tên package.

## Vấn đề / Khiếm khuyết tìm thấy

1. Không nhất quán về module/package
   - `data_ingestion.py` import `ImageClassification.entity.*` trong khi các dataclass thực tế nằm trong `src/entity`. Dễ gây lỗi ImportError khi chạy.

2. Entity files bị trùng lặp / bị nhầm nội dung
   - `src/entity/artifact_entity.py` và `src/entity/config_entity.py` cùng định nghĩa `DataIngestionConfig`. Không có `DataIngestionArtifact` — dẫn đến type hint không tồn tại và tiềm ẩn runtime error.

3. Thiếu kiểm soát credentials và bảo mật
   - Việc authenticate Kaggle sử dụng `KaggleApi().authenticate()` nhưng không rõ cách cấu hình credentials (kaggle.json, biến môi trường). Không có hướng dẫn hoặc kiểm tra rõ ràng.

4. Khả năng chịu lỗi và retry yếu
   - Mọi exception đều bị bắt bằng `except Exception` và re-raise; không có retry/backoff cho lỗi mạng khi download.

5. Không có kiểm tra tính toàn vẹn dữ liệu
   - Không có checksum hoặc kích thước mong đợi để xác nhận file download đầy đủ, hoặc kiểm tra partial/partial-download.

6. Không idempotent / không có khóa chạy đồng thời
   - Nếu một tiến trình khác cùng chạy ingestion, có thể gây ghi đè file zip, giải nén trùng lắp. Không có lock file hoặc atomic move.

7. Lưu IO và atomic write
   - Việc ghi `ingestion_status.json` trực tiếp có thể dẫn đến file trạng thái bị hỏng nếu process bị kill trong khi ghi.

8. Thiếu cấu hình/đầu vào linh hoạt
   - Config dataclass có giá trị mặc định cứng; không thấy cách truyền tham số từ CLI, env, hoặc YAML/JSON config.

9. Logging và observability
   - Dùng `logger` nhưng thông tin log còn thô; không có mức độ log chi tiết cho retry, thời gian download, bandwidth hoặc tiến trình giải nén.

10. Thiếu unit/integration tests và chỉ dẫn chạy
   - Không có tests nhanh cho phần data ingestion; không có readme nhỏ hướng dẫn cấu hình Kaggle credentials.

## Đề xuất cải tiến (mỗi mục kèm ưu/nhược)

1) Sửa cấu trúc entity và import
   - Hành động: sửa `src/entity/artifact_entity.py` để định nghĩa `DataIngestionArtifact` (dataclass) và giữ `DataIngestionConfig` chỉ trong `config_entity.py`.
   - Ví dụ mô tả dataclass artifact:

     - Input/Output contract (đề xuất):
       - zip_file_path: str
       - extracted_dir: str
       - metadata_csv_path: str
       - image_part_1_dir: str
       - image_part_2_dir: str
       - status_file: str
       - message: str

   - Ưu: loại bỏ duplication, rõ ràng contract giữa component và các phần khác.
   - Nhược: cần chỉnh imports ở nhiều chỗ nếu codebase đã dùng tên cũ.

2) Thống nhất package/imports
   - Hành động: sửa import trong `data_ingestion.py` thành relative imports hoặc đúng package `src.entity.config_entity` (hoặc chuyển module vào package `ImageClassification` nếu cần giữ tên đó).
   - Ưu: loại trừ ImportError; cấu trúc rõ ràng.
   - Nhược: nếu repo dùng các tên package khác ở nhiều chỗ, cần search/replace cẩn thận.

3) Xử lý credentials và hướng dẫn
   - Hành động: thêm kiểm tra trước khi authenticate. Hướng dẫn lưu `kaggle.json` hoặc dùng env vars `KAGGLE_USERNAME`/`KAGGLE_KEY`. Trả lỗi rõ ràng nếu thiếu credentials.
   - Ưu: an toàn, dễ debug.
   - Nhược: cần cập nhật docs và CI nếu cần test.

4) Thêm retry với backoff cho download
   - Hành động: implement retry loop simple (3 lần) với sleep tăng dần, hoặc dùng package `tenacity`.
   - Ưu: gia tăng robustness trước lỗi mạng tạm thời.
   - Nhược: thêm dependency nếu dùng tenacity; cần cân nhắc timeout tổng.

5) Atomic writes & temp files
   - Hành động: tải file vào temp path (ví dụ `*.part`), sau khi thành công rename/move đến `local_data_file`. Ghi `status_file` qua temp rồi move.
   - Ưu: tránh corrupted files nếu process bị kill.
   - Nhược: cần xử lý tmp dir cleanup.

6) Thêm kiểm tra tính toàn vẹn và checksum (tùy)
   - Hành động: nếu dataset public có checksum, verify; hoặc kiểm tra file size > 0 và đối chiếu số lượng file giải nén.
   - Ưu: giảm rủi ro dữ liệu lỗi.
   - Nhược: đôi khi không có nguồn checksum.

7) Idempotency và locking
   - Hành động: tạo lockfile (đặt dưới `root_dir/.ingest.lock`) hoặc use OS file lock để tránh chạy song song.
   - Ưu: tránh race condition và corrupt.
   - Nhược: cần cơ chế timeout/cleanup lock nếu process crash.

8) Cải thiện validation và báo cáo
   - Hành động: trả về schema validation (ví dụ số lượng ảnh tối thiểu, kiểm tra header CSV) và thêm `warnings` vs `errors` trong status.
   - Ưu: dễ tích hợp monitoring và alert.

9) Tối ưu trải nghiệm developer
   - Hành động: thêm unit test nhỏ (mock KaggleApi), ví dụ test: khi zip đã tồn tại, không gọi download; test extract/validate logic bằng test fixtures.
   - Ưu: tăng tính an toàn khi refactor.

10) Sử dụng pathlib và typing, nâng chất code
   - Hành động: chuyển từ `os.path` sang `pathlib.Path`, thêm kiểu trả về rõ ràng cho method, tránh broad except, raise custom exceptions.
   - Ưu: code dễ đọc, ít lỗi do string paths.
   - Nhược: thay đổi style, cần test lại toàn bộ module.

## Ví dụ code nhỏ (gợi ý nhanh)

1) Định nghĩa `DataIngestionArtifact` (trong `src/entity/artifact_entity.py`):

```python
from dataclasses import dataclass

@dataclass
class DataIngestionArtifact:
    zip_file_path: str
    extracted_dir: str
    metadata_csv_path: str
    image_part_1_dir: str
    image_part_2_dir: str
    status_file: str
    message: str = ""
```

2) Atomic write pattern (ghi JSON atomic):

```python
from pathlib import Path
import json

def atomic_write_json(path: Path, data: dict):
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    tmp.replace(path)
```

3) Retry skeleton cho download (không cần dependency ngoài):

```python
import time

def retry(func, retries=3, backoff=2):
    last_exc = None
    for i in range(retries):
        try:
            return func()
        except Exception as e:
            last_exc = e
            time.sleep(backoff ** i)
    raise last_exc
```

## Các bước tiếp theo (kỹ thuật)

1. Sửa `src/entity/artifact_entity.py` để định nghĩa `DataIngestionArtifact` như đề xuất.
2. Sửa import trong `src/components/data_ingestion.py` thành absolute/relative phù hợp với cấu trúc repo (ví dụ `from src.entity.config_entity import DataIngestionConfig`).
3. Thêm atomic write và temp file handling cho download + status file.
4. Thêm simple retry/backoff cho download.
5. Viết 2-3 unit tests (mocks) cho: skip-download-if-zip-exists, extract/validate logic với fixture zip, status-file-creation.

## Estimated effort

- Small fixes (1,2): 1–2 hours
- Add retries + atomic writes + lock: 2–4 hours
- Add unit tests and docs: 2–3 hours

## Ghi chú / Assumptions

- Tôi giả sử module `KaggleApi` đang được cấu hình đúng khi chạy trong môi trường dev (kaggle.json hoặc env vars). Cần thêm docs cho phần này.
- Tôi giữ các đề xuất ở mức tối thiểu rủi ro (không đề xuất thay đổi kiến trúc lớn như chuyển qua object storage hoặc data registry), nhưng nếu bạn muốn nâng cấp hơn (ví dụ stream download lên S3), tôi có thể mở rộng kế hoạch.

---

Nếu bạn muốn, tôi có thể thực hiện các thay đổi nhỏ: (A) sửa `artifact_entity.py` để thêm `DataIngestionArtifact`, (B) sửa imports trong `data_ingestion.py` cho khớp cấu trúc hiện tại, và (C) thêm atomic write cho status file — bạn muốn tôi bắt đầu với bước nào?
