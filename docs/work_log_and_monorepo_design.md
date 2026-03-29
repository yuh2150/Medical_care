# Work log & monorepo design notes

> Ghi chú nhanh về những gì đã làm trong repo MedicalCare MLOps, và định hướng nếu dùng **1 repo chung** cho MLOps + RAGOps + AI Agent Ops + QA finetuning.

---

## 1. Những gì đã làm đến thời điểm này

### 1.1. Thiết kế kiến trúc thư mục MLOps chuẩn production

- Đã thiết kế cây thư mục chuẩn production/microservices cho **MedicalCare MLOps Platform (da liễu)**, tập trung vào:
  - Chuẩn đoán bệnh da liễu bằng mô hình ML/Deep Learning (ViT, CNN,...).
  - Hệ thống RAG/QA tư vấn & giải thích dựa trên guideline da liễu.
  - Finetuning / continual learning cho model và RAG.
  - MLOps full-stack: Data Pipeline (Kafka + Spark), Model Pipeline (MLflow style), CI/CD (GitHub Actions, Jenkins), Monitoring (Prometheus, Grafana).
- Kiến trúc thư mục chi tiết được mô tả trong file:
  - `docs/mlops_folder_structure.md`

### 1.2. Cập nhật spec sang phiên bản microservices + MLOps-only

- Ban đầu spec có cả phần **app platform** (backend/frontend cho lịch khám, user-facing app).
- Sau đó theo yêu cầu chỉ tập trung **MLOps platform**, đã:
  - Loại bỏ mô tả phần `app_platform` khỏi spec.
  - Giữ nguyên các khối MLOps cốt lõi: `data`, `pipelines`, `models`, `serving`, `monitoring`, `mlflow_utils`, `visualization`, `rag`, `infra`, `CI/CD`.
  - Chỉnh lại wording và section trong `docs/mlops_folder_structure.md` cho đúng phạm vi **MLOps-only**.

### 1.3. Sinh cây thư mục rỗng ngoài repo cho MLOps

- Dựa trên spec trong `docs/mlops_folder_structure.md`, đã tạo sẵn các thư mục rỗng tương ứng trong repo thật (để có thể bắt đầu code ngay), ví dụ:
  - `requirements/`, `configs/`, `data/`, `artifacts/`, `docs/`, `notebooks/`, `references/`, `reports/`, `models/`, `tests/`, `scripts/`.
  - `src/common/`, `src/data/`, `src/pipelines/`, `src/models/`, `src/evaluation/`, `src/serving/`, `src/monitoring/`, `src/mlflow_utils/`, `src/visualization/`, `src/rag/`.
  - `infra/kubernetes/...`, `infra/helm/...`, `infra/terraform/...`, `infra/compose/`.
  - `.github/workflows/`, `jenkins/`, `deployments/`.
- Các thư mục này hiện **chủ yếu đang rỗng**, đóng vai trò scaffold để sau này đặt code/config đúng chỗ.

Nếu cần xem toàn bộ cấu trúc chi tiết, tham khảo trực tiếp trong:

- `docs/mlops_folder_structure.md`

---

## 2. Dùng 1 repo cho MLOps + RAGOps + AI Agent Ops + QA finetuning?

### 2.1. Có nên dùng 1 repo chung?

Hoàn toàn **có thể** dùng 1 repo cho cả 4 mảng:

- **MLOps**: pipeline dữ liệu, train/evaluate/deploy model da liễu, monitoring.
- **RAGOps**: build index, vector store, retriever, RAG pipeline cho tư vấn & giải thích.
- **AI Agent Ops**: tập trung orchestration nhiều agent (ví dụ: triage agent, guideline agent, scheduling agent) sử dụng model + RAG.
- **QA Finetuning (medical)**: script & pipeline finetune mô hình QA trên dữ liệu y khoa.

Lợi ích khi gom chung 1 repo:

- Dùng chung **core code** (data schema, logging, config, MLflow utils).
- Dùng chung **CI/CD, infra, monitoring** → dễ quản lý.
- Dễ đảm bảo **consistency** giữa model, RAG, agents, QA.

Rủi ro cần chú ý:

- Repo có thể lớn, nên **tổ chức thư mục rõ ràng** và tách bạch domain.
- Cần convention chuẩn cho **tên config, tên pipeline, tên dịch vụ**.

### 2.2. Cách triển khai thực tế (gợi ý)

Với repo hiện tại (đã có MLOps + RAG), ta có thể mở rộng như sau mà **không phá cấu trúc cũ**:

1. Giữ nguyên MLOps core như spec hiện tại:
   - `src/data`, `src/pipelines`, `src/models`, `src/serving`, `src/monitoring`, `src/mlflow_utils`, `src/visualization`.
   - `configs/data`, `configs/models`, `configs/training`, `configs/serving`, `configs/monitoring`, `configs/pipelines`.
2. Xem `src/rag` + `configs/rag` là **khối RAGOps**.
3. Thêm mới 2 khối:
   - **AI Agent Ops** → `src/agents` + `configs/agents`.
   - **QA Finetuning** → `src/finetune` (hoặc `src/qa_finetune`) + dùng thêm file trong `configs/training` / `configs/rag`.

Không cần tách repo, chỉ cần bổ sung thư mục & config tương ứng.

---

## 3. Gợi ý folder structure khi gom 4 mảng trong 1 repo

Dưới đây là **đề xuất high-level** (tương thích với cấu trúc đã có):

```text
medicalcare-mlops-platform/
├── configs/
│   ├── global.yaml
│   ├── paths.yaml
│   ├── logging.yaml
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── serving/
│   ├── monitoring/
│   ├── pipelines/
│   ├── rag/              # RAGOps configs (đã có)
│   ├── agents/           # NEW: config cho AI agents (role, tool, policy ...)
│   └── finetune/         # NEW: config cho QA finetuning (dataset, lr, schedule ...)
│
├── src/
│   ├── common/
│   ├── data/             # MLOps data
│   ├── pipelines/        # MLOps pipelines
│   ├── models/           # MLOps models
│   ├── evaluation/
│   ├── serving/          # FastAPI, KServe, batch jobs
│   ├── monitoring/
│   ├── mlflow_utils/
│   ├── visualization/
│   ├── rag/              # RAGOps: indexing, vector_store, retrievers, pipelines, prompts
│   │
│   ├── agents/           # NEW: AI Agent Ops
│   │   ├── orchestrator/
│   │   │   ├── workflow_engine.py   # điều phối luồng giữa các agent
│   │   │   └── routing_policy.py
│   │   ├── tools/                    # tool dùng bởi agents (call model, RAG, EHR API ...)
│   │   │   ├── diagnosis_tool.py
│   │   │   ├── guideline_lookup_tool.py
│   │   │   └── scheduling_tool.py
│   │   ├── agents_definitions/       # định nghĩa từng agent (prompt, persona, capability)
│   │   │   ├── triage_agent.py
│   │   │   ├── explainer_agent.py
│   │   │   └── qa_agent.py
│   │   └── evaluation/               # đánh giá agent, conversation-level metrics
│   │
│   └── finetune/         # NEW: QA Finetuning
│       ├── datasets/     # loader, preprocessing cho dữ liệu QA y khoa
│       │   ├── med_qa_loader.py
│       │   └── augment_qa_pairs.py
│       ├── training/     # script train/finetune LLM/encoder cho QA
│       │   ├── train_qa_model.py
│       │   └── distillation.py
│       ├── evaluation/   # metric cho QA (BLEU, ROUGE, medical-adequacy ...)
│       │   ├── eval_qa_model.py
│       │   └── human_eval_interface.py
│       └── pipelines/    # pipeline end-to-end cho QA finetuning
│           └── qa_finetune_pipeline.py
│
├── infra/                # dùng chung cho tất cả (ML, RAG, agents, finetune)
│   ├── docker/
│   ├── kubernetes/
│   ├── helm/
│   ├── terraform/
│   └── compose/
│
├── .github/workflows/    # CI/CD chung (build, test, train, deploy, eval agent, eval QA)
├── jenkins/
└── deployments/
```

### 3.1. Luồng triển khai (gợi ý giản lược)

1. **MLOps core**
   - Xây `src/data`, `src/models`, `src/pipelines`, `src/serving`, `src/monitoring`, `src/mlflow_utils` theo spec hiện tại.
   - Thiết lập MLflow, Kafka/Spark, Prometheus/Grafana.
2. **RAGOps**
   - Hoàn thiện `src/rag` (indexing, vector_store, retrievers, pipelines, prompts) + `configs/rag`.
   - Đảm bảo RAG **log vào MLflow/monitoring** (latency, hit-rate, answer quality).
3. **QA Finetuning**
   - Thêm `src/finetune` + `configs/finetune`.
   - Viết pipeline `qa_finetune_pipeline.py` để:
     - Load dữ liệu QA y khoa.
     - Train/finetune model QA.
     - Log metrics vào MLflow.
4. **AI Agent Ops**
   - Thêm `src/agents` + `configs/agents`.
   - Xây `orchestrator` + `tools` để agents biết cách gọi:
     - Model chẩn đoán da liễu (từ `src/serving`).
     - RAG QA/giải thích (từ `src/rag`).
     - Các service khác (EHR, scheduling) nếu có.
   - Thêm test & metric cho **conversation level**, ví dụ: mức độ đúng guideline, độ an toàn.

---

## 4. Gợi ý commit đầu tiên cho file này

Bạn có thể commit file này cùng với cấu trúc thư mục đã sinh ra, ví dụ (message gợi ý):

> `chore(docs): add work log and monorepo design for MedicalCare MLOps`

Sau này mỗi khi có thay đổi lớn về kiến trúc (thêm agents, thêm finetune pipeline, thay đổi thư mục), bạn có thể cập nhật file này để theo dõi lịch sử kiến trúc ở mức high-level.