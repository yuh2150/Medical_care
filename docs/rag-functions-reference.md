# RAG Functions Reference

Tai lieu nay tong hop va giai thich toan bo ham/class trong `src/rag`.
Muc tieu: de tra cuu nhanh luong du lieu, trach nhiem tung module, dau vao/dau ra, va cac luu y van hanh.

## 1. Kien truc tong quan

RAG stack hien tai chia thanh cac lop:

- `core`: settings + exceptions.
- `database/postgres`: model va session DB cho metadata/chunks.
- `repositories`: thao tac CRUD theo domain (`documents`, `chunks`).
- `storage`: luu file goc tren MinIO/S3-compatible.
- `vectorstores`: thao tac Qdrant (collection, upsert/search/delete/list).
- `retrievers`: semantic/lexical/hybrid/reranker va factory.
- `pipeline`: orchestration API-level (upload/ingest/query/reindex/admin).
- `processing`: post-process chunk tai local ingestion path cu.

Data flow chinh:

1. Upload file -> MinIO + tao `rag_documents`.
2. Ingest -> parse file -> chunk -> embed + index vao Qdrant -> luu `rag_chunks`.
3. Query -> build retriever -> lay contexts -> tra answer.
4. Admin/reindex/delete/update -> dong bo Postgres + Qdrant + MinIO.

---

## 2. `src/rag/core/exceptions.py`

### `class RagError(Exception)`
- Base exception cho RAG.

### `class RagIndexNotReadyError(RagError)`
- Nem ra khi index chua san sang va khong the build on-demand.

### `class RagConfigError(RagError)`
- Nem ra khi config RAG khong hop le.

---

## 3. `src/rag/core/settings.py`

### `_to_bool(value, default) -> bool`
- Chuyen env string sang bool (`1/true/yes/...`).

### `_to_int(value, default) -> int`
- Parse int an toan, loi thi ve default.

### `_to_float(value, default) -> float`
- Parse float an toan, loi thi ve default.

### `class RagSettings`
- Dataclass runtime cho RAG.
- Gom: `top_k`, `min_score`, chunk params, embedding model, ingest batch/retries...

### `RagSettings.from_config() -> RagSettings`
- Load config tu `configs/config.yaml` (manifest includes).
- Merge env override theo `APP_ENV`.
- Ap env runtime override (`RAG_TOP_K`, `RAG_EMBEDDING_MODEL_NAME`, ...).

### `_deep_merge_dict(base, override) -> Any`
- Merge dict de quy khi load config.

---

## 4. `src/rag/database/postgres/models.py`

### `class RagBase(DeclarativeBase)`
- SQLAlchemy declarative base.

### `class DocumentStatus(str, enum.Enum)`
- Trang thai document: `uploaded`, `processing`, `chunked`, `indexed`, `failed`.

### `class RagDocument`
- Bang metadata document.
- Chua thong tin object storage, checksum, status, retry/error.

### `class RagChunk`
- Bang chunks da cat.
- Lien ket `document_id`, offset, `vector_point_id` trong Qdrant.

---

## 5. `src/rag/database/postgres/session.py`

### `_db_url() -> str`
- Build DB URL theo thu tu uu tien:
  - `RAG_DATABASE_URL`, `APP_DATABASE_URL`, `DATABASE_URL`, `POSTGRES_URL`
  - fallback tu `POSTGRES_HOST/PORT/USER/PASSWORD/DB`.

### `get_engine()`
- Lazy singleton SQLAlchemy engine.

### `_get_session_local()`
- Lazy singleton sessionmaker.

### `init_rag_db() -> None`
- Tao table neu chua co (`metadata.create_all`).

### `get_rag_session() -> Generator[Session, None, None]`
- Yield session (generator style).

### `rag_session_scope() -> contextmanager`
- Context manager de mo/dong session an toan.

---

## 6. `src/rag/repositories/documents.py`

### `class DocumentRepository`
- Adapter CRUD cho `RagDocument`.

### `get(document_id)`
- Lay document theo PK.

### `get_by_checksum(checksum, tenant_id)`
- Ho tro dedup upload theo checksum.

### `list_by_status(statuses, limit)`
- Lay danh sach theo status de ingest_pending.

### `list_by_tenant(tenant_id, limit)`
- Lay docs theo tenant.

### `create(...)`
- Tao document record moi voi status `uploaded`.

### `update_status(document_id, status, error_message=None, retry_count=None)`
- Cap nhat status va thong tin retry/error.

### `update_object_and_checksum(...)`
- Dung cho update/re-upload file cung document_id.

### `delete(document_id) -> bool`
- Xoa document record.

---

## 7. `src/rag/repositories/chunks.py`

### `class ChunkRepository`
- Adapter CRUD cho `RagChunk`.

### `replace_document_chunks(document_id, tenant_id, chunks)`
- Xoa chunk cu cua document, insert full chunk moi.
- Dung sau khi index/reindex xong.

### `list_by_document(document_id)`
- Liet ke chunks cua mot document.

### `list_by_tenant(tenant_id, limit)`
- Lay chunks theo tenant (phuc vu lexical retrieval).

### `list_point_ids_by_document(document_id)`
- Lay danh sach `vector_point_id` de xoa trong Qdrant.

### `delete_by_document(document_id)`
- Xoa chunks theo document.

---

## 8. `src/rag/storage/minio_client.py`

### `class MinioConfig`
- Cac thong so MinIO/S3.

### `MinioConfig.from_env()`
- Load endpoint/key/secret/bucket/prefix tu env.

### `class MinioStorageClient`

### `__init__(config=None)`
- Khoi tao boto3 s3 client.

### `_normalize_key(key)`
- Chuan hoa object key theo prefix.

### `upload_bytes(key, data, content_type=None) -> str`
- Upload bytes, tra ve URI `s3://bucket/key`.

### `download_bytes(key) -> bytes`
- Download bytes theo key.

### `object_exists(key) -> bool`
- Kiem tra object co ton tai.

### `delete_object(key) -> None`
- Xoa object.

### `list_objects(prefix=None) -> Iterator[str]`
- Liet ke object keys theo prefix.

### `parse_s3_uri(uri) -> Tuple[bucket, key]`
- Parse URI S3.

---

## 9. `src/rag/vectorstores/qdrant_store.py`

### Helper funcs

### `_to_bool`, `_to_int`, `_safe_name`, `_to_distance`
- Parse env/sanitize ten collection/map distance.

### `class QdrantConfig`
- Runtime config cho Qdrant:
  - host/url/api_key
  - collection naming theo tenant/env
  - `prefer_grpc`
  - `vector_size`

### `QdrantConfig.from_env()`
- Load env (`QDRANT_*`, `RAG_*`).

### `class QdrantVectorStore`

### `_build_client()`
- Khoi tao `QdrantClient` voi `prefer_grpc` va api key neu co.

### `_get_embeddings()`
- Lazy + cache embedding model (HuggingFace).

### `resolve_collection_name(tenant_id="default", collection_name=None)`
- Ten collection theo policy:
  - base collection
  - suffix tenant (neu bat)
  - suffix env (neu bat)

### `_ensure_collection(collection_name)`
- Neu chua co thi tao collection.
- `VectorParams(size=vector_size, distance=config.distance)`.

### `_get_langchain_store(...)`
- Tra ve `langchain_qdrant.QdrantVectorStore` da bind client+collection+embedding.

### `_build_document_filter(document_ids)`
- Tao filter theo `document_id`.
- Ho tro ca payload cu (`document_id`) va payload moi (`metadata.document_id`).

### `_extract_payload_fields(payload)`
- Chuan hoa payload output cho ca 2 dinh dang:
  - flat (`document_id`, `text`, ...)
  - nested (`metadata.*`, `page_content`).

### `upsert_chunks(chunks, tenant_id="default", collection_name=None) -> List[str]`
- Chuyen chunks -> LangChain `Document`.
- Tao `point_id` on dinh (uuid5 neu khong co explicit id).
- Goi `store.add_documents(documents, ids=point_ids)`.

### `delete_points(point_ids, ...)`
- Xoa points theo point IDs.

### `delete_documents(document_ids, ...)`
- Xoa points theo filter document ids.

### `query(question, top_k=6, document_ids=None, ...) -> List[Dict]`
- Embed query -> Qdrant search -> map ve payload API.

### `list_points(tenant_id="default", limit=20000, ...) -> List[Dict]`
- Scroll collection theo page, tra danh sach points.

### `add_documents(documents, ...)`
- Wrapper compatibility cho LangChain add.

### `similarity_search(query, k=5, ...)`
- Wrapper compatibility cho LangChain similarity.

### `class LCQdrantStore(QdrantVectorStore)`
- Alias de backward-compat ten class cu.

---

## 10. `src/rag/retrievers/base.py`

### `normalize_documents(documents)`
- Loai bo docs rong truoc khi index/lexical.

### `document_to_payload(doc, default_score=0.0)`
- Chuyen `Document` -> payload thong nhat (`score`, `document_id`, `chunk_id`, `source_uri`, `text`).

---

## 11. `src/rag/retrievers/config.py`

### `_env_bool`, `_env_int`, `_env_float`
- Parse env cho retrieval config.

### `class RetrievalConfig`
- Cac knob retrieval:
  - `use_dense`, `use_bm25`, `use_hybrid`, `use_reranker`
  - `dense_k`, `bm25_k`, `final_k`
  - weights, threshold, traffic ratio...

### `RetrievalConfig.from_settings(settings)`
- Build config theo RagSettings + env overrides.

### `should_enable_reranker(cfg, query, tenant_id) -> bool`
- Quy dinh co bat reranker theo sampling ratio deterministic (hash query+tenant).

---

## 12. `src/rag/retrievers/semantic.py`

### `class QdrantDenseRetriever(BaseRetriever)`
- Adapter dense retriever tren `QdrantVectorStore` cua project.

### `_get_relevant_documents(query, run_manager=None)`
- Goi `vectors.query(...)` -> map sang `Document` voi metadata score/ids/source.

### `build_semantic_retriever(...) -> BaseRetriever`
- Uu tien LangChain-native Qdrant retriever (`langchain_community.vectorstores.Qdrant`).
- Neu khong tuong thich version, fallback ve `QdrantDenseRetriever`.
- Neu co `document_ids`, fallback adapter de giu filter chinh xac.

---

## 13. `src/rag/retrievers/lexical.py`

### `_to_doc(row) -> Document`
- Convert row chunk DB thanh `Document`.

### `build_bm25_retriever(rows, k=20)`
- Build BM25 retriever tu danh sach lexical rows.

---

## 14. `src/rag/retrievers/hybrid.py`

### `build_hybrid_retriever(semantic_retriever, lexical_retriever, dense_weight=0.7, bm25_weight=0.3)`
- Dung `EnsembleRetriever` de combine dense + lexical.
- Luu y: semantic branch van dung query embedding; lexical branch bo sung keyword exact-match.

---

## 15. `src/rag/retrievers/reranker.py`

### `build_compression_retriever(base_retriever, embeddings, similarity_threshold=0.25)`
- Tao `ContextualCompressionRetriever` voi `EmbeddingsFilter`.
- Muc tieu: loc context bang do tuong dong embedding sau buoc retrieve ban dau.

---

## 16. `src/rag/retrievers/factory.py`

### `_invoke_retriever(retriever, query)`
- Goi retriever theo API co san (`invoke` hoac `get_relevant_documents`).

### `build_retriever(cfg, vectors, tenant_id, document_ids=None, lexical_rows=None, enable_reranker=None)`
- Build semantic/lexical/hybrid theo config.
- Optionally wrap reranker.
- Log mode dang dung.

### `retrieve_payloads(retriever, query, limit)`
- Invoke retriever va convert output sang payload dict.

---

## 17. `src/rag/retrievers/vector_retriever.py`

### `class RagChunkView`
- DTO chunk cho compatibility layer.

### `class RagRetrievalResult`
- DTO ket qua retrieval (`chunk`, `score`).

### `class VectorRetriever`
- Wrapper cu de tuong thich code truoc day.

### `__init__(...)`
- Build `QdrantVectorStore` tu embedding model.

### `query(question, top_k=None)`
- Goi semantic retriever, map ve `RagRetrievalResult`.

---

## 18. `src/rag/pipeline/types.py`

### `class RagAnswer`
- DTO response cua chat (`answer`, `contexts`).

### `class VectorIndexResult`
- DTO response index summary.

---

## 19. `src/rag/pipeline/embed_index_pipeline.py`

### `class EmbedAndIndexPipeline`
- Pipeline compatibility cho vector indexing.

### `__init__(...)`
- Khoi tao settings + vector store.

### `run(documents, collection_name=None) -> VectorIndexResult`
- Chuyen docs thanh chunk payload.
- Bo qua docs thieu `document_id` hoac text rong.
- Upsert vao Qdrant qua `upsert_chunks`.
- Tra summary index.

---

## 20. `src/rag/pipeline/load_chunk_pipeline.py`

### `class LoadAndChunkPipeline`
- Legacy local-file pipeline.

### `run(directory=None)`
- Hien tai chu dong raise `RagError` de buoc dung luong moi (upload/ingest APIs).

---

## 21. `src/rag/pipeline/ingestion_service.py`

### `class IngestionResult`
- DTO ket qua ingest 1 document.

### `_sha256_bytes(data)`
- Tao checksum cho dedup.

### `_parse_pdf_bytes(data)`
- Parse PDF text bang `pypdf`.

### `_chunk_text(text, chunk_size, overlap)`
- Cat text theo char window + overlap.

### `class RagIngestionService`

### `__init__(settings=None)`
- Tao storage client + lazy vector store.

### `_ensure_db()`
- Dam bao DB schema ton tai.

### `_get_vectors()`
- Lazy tao `QdrantVectorStore`.

### `upload_document(file_name, content, content_type, tenant_id="default")`
- Dedup theo checksum.
- Upload object len MinIO.
- Tao record `rag_documents` status `uploaded`.

### `ingest_document(document_id)`
- Retry wrapper cho ingest 1 document.
- Neu fail qua retry -> update status `failed`.

### `_ingest_document_once(document_id, retry_count)`
- Lay doc metadata.
- Download object.
- Parse text (PDF/plain).
- Chunk text.
- Cap nhat status `processing` -> `chunked` -> `indexed`.
- Xoa vectors cu cua doc (idempotent), upsert vectors moi.
- Replace chunks trong Postgres.

### `ingest_pending(batch_size=None, tenant_id=None)`
- Batch ingest cac doc `uploaded`.

### `delete_document(document_id, tenant_id="default", delete_object=True)`
- Xoa vectors (uu tien point_ids), xoa chunks, xoa document record.
- Optionally xoa object tren MinIO.

### `update_document(document_id, file_name, content, content_type, tenant_id="default", reindex=True)`
- Re-upload object cho doc co san.
- Reset status `uploaded`.
- Xoa vectors/chunks cu.
- Optionally reindex ngay.

### `reindex_document(document_id, tenant_id="default")`
- Re-ingest 1 document.

### `reindex_tenant(tenant_id, batch_size=None)`
- Reindex nhieu docs theo tenant.

---

## 22. `src/rag/pipeline/query_service.py`

### `class RagQueryService`

### `query(question, top_k=None, tenant_id="default")`
- Build `RetrievalConfig`.
- Xac dinh `document_ids` khi collection khong tach tenant.
- Build lexical rows neu BM25 bat.
- Build retriever tu factory (co/khong reranker).
- Tra contexts da loc theo `min_score`.
- Co fallback direct `vectors.query(...)` neu optional langchain modules gap loi.

---

## 23. `src/rag/pipeline/admin_service.py`

### `_chunk_key(document_id, chunk_id)`
- Tao key tuple de so khop DB va Qdrant.

### `class RagAdminService`

### `check_sync(tenant_id="default", sample_size=50, limit=20000)`
- So sanh chunks trong Postgres va points trong Qdrant.
- Tra ve:
  - so luong orphan chunks (co DB, thieu vector)
  - so luong orphan vectors (co vector, thieu DB)
  - mau sample de debug.

---

## 24. `src/rag/pipeline/rag_pipeline.py`

### `class RAGPipeline`
- Facade end-to-end de API layer goi.

### `__init__(settings=None)`
- Tao services va manifest path (`index_dir/manifest.json`).

### `_get_query_service()`
- Lazy tao `RagQueryService`.

### `upload(...)`
- Proxy den ingestion service upload.

### `ingest(document_id=None, batch_size=None, tenant_id="default")`
- Ingest 1 doc hoac ingest pending batch.
- Ghi manifest index summary.

### `_index_ready()`
- Check file manifest ton tai.

### `ask(question, top_k=None, tenant_id="default") -> RagAnswer`
- Validate `RAG_ENABLED`.
- Neu index chua ready:
  - build on-demand neu config cho phep
  - hoac nem `RagIndexNotReadyError`.
- Query contexts.
- Neu khong co context: tra thong bao fallback.
- Neu co context: tra answer template grounded + list source.

### `delete_document`, `update_document`, `reindex_document`, `reindex_tenant`
- Proxy admin mutation actions toi ingestion service.

### `get_default_rag_pipeline()`
- Singleton pipeline cho FastAPI.

---

## 25. `src/rag/processing/processing.py`

### `class ChunkPostProcessor`

### `__init__(tokenizer, max_tokens, chunk_overlap)`
- Khoi tao text splitter neu co `langchain_text_splitters`.

### `_fallback_split(text)`
- Split fallback theo token window khi splitter khong available.

### `process(docs)`
- Tach cac chunk vuot `max_tokens`.
- Giu chunk hop le va log thong ke.

### `sanitize_documents(documents)`
- Loai metadata phuc tap khong serializable (neu co langchain helper).
- Neu khong co dependency thi tra nguyen input.

---

## 26. Cac file `__init__.py`

- `src/rag/__init__.py`
- `src/rag/core/__init__.py`
- `src/rag/database/__init__.py`
- `src/rag/database/postgres/__init__.py`
- `src/rag/pipeline/__init__.py`
- `src/rag/repositories/__init__.py`
- `src/rag/retrievers/__init__.py`
- `src/rag/storage/__init__.py`
- `src/rag/vectorstores/__init__.py`

Vai tro:
- Danh dau package Python.
- Export symbols chinh cho import gon.
- Khong chua logic nghiep vu phuc tap.

---

## 27. Luu y van hanh quan trong

- Dong bo embedding model giua ingest/query la bat buoc.
- Neu doi embedding dimension, can tao collection moi hoac migrate.
- Payload Qdrant nen ho tro ca metadata nested va flat key de backward compatibility.
- Tenant isolation: can xac nhan `collection_per_tenant` bat/tat va policy filter phu hop.
- Reindex luon phai dam bao idempotent (xoa vector cu truoc khi upsert).

---

## 28. Quick map: API -> service -> storage

- Upload API -> `RAGPipeline.upload` -> `RagIngestionService.upload_document` -> MinIO + `rag_documents`.
- Ingest API -> `RAGPipeline.ingest` -> `RagIngestionService.ingest_document|ingest_pending` -> Qdrant + `rag_chunks`.
- Chat API -> `RAGPipeline.ask` -> `RagQueryService.query` -> retriever factory -> Qdrant/BM25.
- Admin sync API -> `RagAdminService.check_sync` -> compare Postgres chunks vs Qdrant points.
