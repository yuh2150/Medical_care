# RAG Folder Guide

Tai lieu nay tong hop toan bo folder `src/agents/rags`, gom:
- muc dich tung folder
- file chinh trong tung folder
- class va function quan trong
- luong chay ingestion va query

Muc tieu la de doc nhanh, tra cuu nhanh, va hieu cach RAG nay dang duoc to chuc trong repo.

## 1. Tong quan kien truc

RAG trong repo nay chia thanh 4 lop chinh:

- `application`: model va use case ingestion.
- `services`: facade/adapter service cho ingestion va query.
- `domain`: entity, interface, exception cua domain.
- `infrastructure` va `ingestion`: adapter thuc te cho file, embedding, vector store, doc parsing.
- `orchestration`: entrypoint cho Airflow hoac call tu service layer.
- `schemas`, `constants`, `utils`, `cache`, `indexing`: helper va cau hinh ho tro.

Luong chay chinh:

1. Resolve source documents tu dataset local.
2. Chunk tai lieu thanh cac `DocumentChunk`.
3. Embed chunk va upsert vao vector store.
4. Luu summary ingestion.
5. Khi query, `Rag` dung LLM + tool search docs de tra loi.

---

## 2. Cay thu muc va y nghia

### `src/agents/rags/`

Thu muc goc cua toan bo stack RAG. Chua config, orchestration, ingestion, query service, adapter, cache, indexing va helper.

### `application/`

Chua model input/output va use case cap application cho ingestion.

### `services/`

Chua cac facade service va logic van hanh: ingestion, indexing, chunking, dataset resolve, query generation, summarize.

### `services/application/`

Chua service query runtime, dac biet la class `Rag` va singleton `rag_service`.

### `services/domain/generator/`

Chua generator cho REST va SSE, co tool-call flow, prompt build, va streaming.

### `domain/`

Chua dataclass entity, interface abstract, exception chung cua ingestion domain.

### `infrastructure/`

Chua adapter thuc te cho vector store, embedding, metadata repository.

### `infrastructure/vector_stores/`

Chua client doc Chroma de query trong runtime RAG.

### `infrastructure/embeddings/`

Chua embedding service kompatible voi LangChain.

### `ingestion/`

Chua loader, processor va store phuc vu parse tai lieu.

### `orchestration/`

Chua entrypoint cho Airflow tasks va build request/use case.

### `schemas/`

Chua schema input cho retrieval/search.

### `constants/`

Chua enum va prompt template.

### `cache/`

Chua cache layer cho LLM responses.

### `indexing/`

Chua helper tao collection, embedding factory, document id, va indexing config.

### `utils/`

Chua logger va text processing helper.

---

## 3. File hoac module theo tung folder

### 3.1 `rag_pipeline_config.py`

#### `class RagPipelineConfig `
- Muc dich: giu default config cho ingestion pipeline va DAG.
- Thuoc tinh chinh:
  - `dataset_name`
  - `dataset_folder`
  - `persist_directory`
  - `vector_backend`
  - `tenant_id`
  - `batch_size`
  - `overwrite`
  - `emit_metrics`
- Thuoc tinh tinh toan:
  - `dataset_subfolder`: duong dan dataset con.
  - `collection_name`: ten collection vector store.

#### `sanitize_bucket_name(name: str) -> str`
- Chuan hoa ten bucket: thay `_` bang `-` va lower-case.

---

### 3.2 `application/models.py`

#### `class IngestionRequest`
- Muc dich: request chinh cho ingestion.
- Gom dataset, collection, persist directory, backend, tenant, batch size va co che overwrite.
- `dataset_subfolder`: noi dataset_folder + dataset_name.
- `run_key`: hash deterministics de dinh danh mot ingestion run.

#### `class ResolveSourceResponse`
- Tra ve danh sach file source da resolve duoc.

#### `class ParseChunkResponse`
- Tra ve so document, so chunk va duong dan cache chunk.

#### `class IndexResponse`
- Tra ve so chunk da index.

#### `class PersistSummaryResponse`
- Tra ve duong dan summary ingestion.

#### `class IngestionResult`
- Ket qua tong hop cua mot ingestion run.

#### `class DagParams`
- Params loose de nhan tu Airflow hoac dict config.
- `to_request(defaults)`: merge params vao request mac dinh.

---

### 3.3 `application/use_cases/ingestion_use_case.py`

#### `class RagIngestionUseCase`
- Muc dich: dieu phoi toan bo ingestion flow.
- Dependencies:
  - `dataset_source`
  - `chunker`
  - `embeddings`
  - `vector_store`
  - `metadata_repository`

#### `resolve_source(request)`
- Resolve source files tu dataset folder.

#### `parse_and_chunk(request, source_files)`
- Chunk tai lieu va luu chunk cache vao `artifacts/rag_ingestion/chunks`.

#### `embed_and_index(request, chunks_cache_path)`
- Doc chunk cache, tao embedding, upsert vao vector store.
- Neu run da completed va `overwrite=False` thi bo qua.

#### `persist_summary(request, total_documents, total_chunks, indexed_chunks, started_at)`
- Luu ingestion summary qua metadata repository.

#### `run(request)`
- Chay full flow: resolve -> chunk -> index -> summary.

---

### 3.4 `services/rag_ingestion_service.py`

#### `class RagIngestionService`
- Facade backward-compatible cho ingestion full flow.

#### `run(request)`
- Tao use case va chay `RagIngestionUseCase.run()`.

#### `run_from_params(params=None)`
- Build request tu params dict va chay ingestion.

---

### 3.5 `services/load_and_chunk_service.py`

#### `class LoadAndChunkService`
- Facade compat cho parse + chunk tai lieu.

#### `read_and_chunk(files, batch_size=64)`
- Nhan 1 file hoac list file, tra ve list chunk.

---

### 3.6 `services/document_indexing_service.py`

#### `class DocumentIndexingService`
- Muc dich: embed va index chunk vao vector store.

#### `index_documents(chunks, collection_name, persist_directory)`
- Tao embedding va upsert vao Qdrant qua `VectorStoreService`.

---

### 3.7 `services/dataset_download_service.py`

#### `class DatasetDownloadService`
- Facade compat cho resolve dataset source.

#### `download_dataset(dataset_name, target_folder)`
- Tra ve thong tin folder va danh sach file source.

---

### 3.8 `services/vectorstore_service.py`

#### `class VectorStoreService`
- Application-facing service cho thao tac vector index.

#### `collection_exists(persist_directory, collection_name)`
- Kiem tra collection trong Qdrant.

#### `ensure_collection(persist_directory, collection_name)`
- Tao collection neu chua co.

#### `upsert(persist_directory, collection_name, chunks, embeddings)`
- Upsert chunk + embedding vao Qdrant.

---

### 3.9 `services/chunk_storage_service.py`

#### `class ChunkStorageService`
- Facade compat de luu ingestion metadata.

#### `is_completed(run_key)`
- Kiem tra run da xong chua.

#### `save_summary(run_key, summary)`
- Luu summary ingestion dang JSON.

---

### 3.10 `services/application/rag.py`

#### `class Rag`
- Muc dich: runtime query RAG.
- Tao LLM, tool search docs, generator REST/SSE, Langfuse tracing, chat history cache.

#### `get_session_history(session_id=None)`
- Lay chat history tu Langfuse va cache tam.

#### `_build_guardrails_messages(question, session_id, user_id)`
- Tao message context cho guardrails.

#### `get_response(question, session_id=None, user_id=None, guardrails=None)`
- Tra loi REST/non-streaming.

#### `get_sse_response(question, session_id, user_id, guardrails=None)`
- Tra loi streaming SSE.

#### `rag_service`
- Singleton instance de dung lai trong app.

Luu y quan trong:
- Core query logic da co trong file nay.
- Tuy nhien API chat public hien tai chua duoc expose ro rang trong FastAPI, nen muon hoi truc tiep tu HTTP thi can noi route vao service nay.

---

### 3.11 `services/domain/generator/base.py`

#### `class BaseGeneratorService`
- Base class cho REST va SSE generator.
- Dinh nghia prompt load, tool execution, trace context va contract cho cac phase generate.

#### `_update_trace_context(session_id=None, user_id=None)`
- Cap nhat Langfuse trace context.

#### `_execute_single_tool(tool_call)`
- Chay 1 tool call va tra ve `ToolMessage`.

#### `_execute_tools(tool_calls, messages, session_id=None, user_id=None)`
- Chay nhieu tool call song song va gan ket qua vao message list.

#### `_initial_llm_call(...)`, `_create_message(...)`, `_rag_generation(...)`
- Abstract methods, duoc cai dat trong REST va SSE subclass.

---

### 3.12 `services/domain/generator/rest_api.py`

#### `class RestApiGeneratorService`
- Generator cho REST API.

#### `_initial_llm_call(...)`
- Goi LLM lan 1 de xac dinh co tool call hay khong.

#### `_create_message(...)`
- Tich hop initial call va tool execution.

#### `_rag_generation(...)`
- Tao prompt RAG cuoi cung tu context roi goi LLM.

#### `generate(...)`
- Entry point REST generation.

---

### 3.13 `services/domain/generator/sse.py`

#### `class SSEGeneratorService`
- Generator streaming cho SSE.

#### `_initial_llm_call(...)`
- Stream event tu LLM de phat hien tool call.

#### `_create_message(...)`
- Parse stream va gom tool call neu co.

#### `_rag_generation(...)`
- Stream cau tra loi RAG.

#### `generate_stream(...)`
- Entry point streaming end-to-end.

---

### 3.14 `services/domain/summarize.py`

#### `class SummarizeService`
- Tinh nang tom tat history chat.

#### `_summarize_and_truncate_history(chat_history, keep_last=4, session_id=None, user_id=None)`
- Tom tat cac message cu, giu lai cac message gan nhat.

---

### 3.15 `domain/models.py`

#### `class DocumentChunk`
- Entity chunk document.

#### `class RetrievedChunk`
- Entity chunk duoc retrieve kèm score.

#### `class ChatAnswer`
- Ket qua tra loi + contexts.

#### `class IngestionSummary`
- Summary ingestion voi started/finished time.

#### `duration_seconds`
- Tinh thoi gian ingestion.

#### `utcnow()`
- Tra ve datetime UTC hien tai.

---

### 3.16 `domain/interfaces.py`

#### `class DatasetSourcePort`
- Contract resolve document source.

#### `class DocumentChunkerPort`
- Contract chunk document.

#### `class EmbeddingProviderPort`
- Contract embed text.

#### `class VectorStorePort`
- Contract thao tac vector store.

#### `class IngestionMetadataRepositoryPort`
- Contract luu/check ingestion summary.

#### `class RetrieverPort`
- Contract retrieve context cho query.

#### `class LLMGeneratorPort`
- Contract sinh answer tu contexts.

---

### 3.17 `domain/exceptions.py`

#### `class RagIngestionError`
- Base exception cua ingestion.

#### `class ConfigResolutionError`
- Loi config ingestion.

#### `class DatasetSourceError`
- Loi resolve/download source.

#### `class DocumentProcessingError`
- Loi parse/chunk document.

#### `class EmbeddingError`
- Loi tao embedding.

#### `class VectorStoreError`
- Loi thao tac vector store.

#### `class MetadataPersistenceError`
- Loi luu summary metadata.

---

### 3.18 `infrastructure/adapters/local_dataset_source_adapter.py`

#### `class LocalDatasetSourceAdapter`
- Resolve file local trong folder dataset.

#### `resolve(dataset_name, target_folder)`
- Loc file hop le: `.pdf`, `.txt`, `.md`, `.docx`.

---

### 3.19 `infrastructure/adapters/simple_document_chunker_adapter.py`

#### `class SimpleDocumentChunkerAdapter`
- Chunker don gian cho batch ingestion va test local.

#### `chunk_documents(file_paths, batch_size)`
- Doc file va cat thanh chunk.

#### `_read_text(file_path)`
- Doc text tu `.txt`, `.md`, hoac `.pdf`.

#### `_chunk_text(file_path, text, batch_size)`
- Tao `DocumentChunk` voi metadata vi tri, source path va batch info.

---

### 3.20 `infrastructure/adapters/sentence_transformer_embedding_adapter.py`

#### `class SentenceTransformerEmbeddingAdapter`
- Adapter embedding dung `sentence-transformers`.

#### `embed_texts(texts)`
- Tra ve vector da normalize.

---

### 3.21 `infrastructure/adapters/qdrant_vector_store_adapter.py`

#### `class QdrantVectorStoreAdapter`
- Adapter Qdrant cho ingestion.

#### `collection_exists(collection_name)`
- Kiem tra collection ton tai.

#### `ensure_collection(collection_name)`
- Tao collection neu chua co.

#### `upsert_chunks(collection_name, chunks, embeddings)`
- Chuyen chunk thanh point va upsert vao Qdrant.

---

### 3.22 `infrastructure/adapters/chroma_vector_store_adapter.py`

#### `class ChromaVectorStoreAdapter`
- Adapter Chroma cho ingestion fallback/compat.

#### `collection_exists(collection_name)`
- Kiem tra collection.

#### `ensure_collection(collection_name)`
- Tao collection neu chua co.

#### `upsert_chunks(collection_name, chunks, embeddings)`
- Upsert chunk vao Chroma.

---

### 3.23 `infrastructure/adapters/json_metadata_repository.py`

#### `class JsonMetadataRepository`
- Luu metadata ingestion thanh file JSON.

#### `is_completed(run_key)`
- Doc summary file va kiem tra status completed.

#### `save_summary(run_key, summary)`
- Ghi summary ra file.

---

### 3.24 `infrastructure/vector_stores/chroma_client.py`

#### `_format_docs(docs, scores=None)`
- Format ket qua retrieve thanh chuoi.

#### `class ChromaClientService`
- Client runtime de search trong Chroma.

#### `_connect()`
- Lazy connect den Chroma collection.

#### `retrieve_vector(query, top_k=3, with_score=False, metadata_filter=None, min_score=None)`
- Tim document theo semantic search, co the tra score va filter metadata.

---

### 3.25 `infrastructure/embeddings/embeddings.py`

#### `class EmbeddingService`
- LangChain Embeddings implementation.

#### `embed_query(text)`
- Embed 1 query.

#### `embed_documents(texts)`
- Embed nhieu documents.

#### `embedding_service`
- Singleton embedding service cho runtime search.

---

### 3.26 `ingestion/loaders/document_discovery.py`

#### `class DocumentDiscoveryService`
- Tim file hop le trong mot folder.

#### `list_supported_files(dir_path)`
- Tra ve file `.pdf`, `.doc`, `.docx`.

---

### 3.27 `ingestion/loaders/docling_converter.py`

#### `create_docling_converter()`
- Tao `DocumentConverter` cua Docling cho PDF/DOCX.
- Co cau hinh OCR tat, table structure bat.

---

### 3.28 `ingestion/loaders/docling_reader.py`

#### `class DoclingReader`
- Doc tai lieu bang docling khi optional dependencies co san.

#### `read(file_path)`
- Tra ve `Document` list tu file dau vao.

---

### 3.29 `ingestion/processors/chunk_postprocessor.py`

#### `class ChunkPostProcessor`
- Post-process chunk sau khi load/parse.

#### `process(docs, source)`
- Cat them neu chunk qua dai va gan metadata chunk order, token count, source.

---

### 3.30 `ingestion/stores/minio_document_store.py`

#### `class MinioDocumentStore`
- Luu/lay pickle object qua MinIO helper.

#### `save_pickle(data, s3_path)`
- Serialize object ra stream va upload.

#### `load_pickle(s3_path)`
- Download va deserialize pickle.

---

### 3.31 `orchestration/ingestion_entrypoint.py`

#### `default_request()`
- Tao request mac dinh tu env/config.

#### `build_request(params)`
- Merge params vao default request.

#### `build_use_case(request)`
- Chon vector backend va tao `RagIngestionUseCase`.

---

### 3.32 `orchestration/airflow_tasks.py`

#### `resolve_ingestion_request(params)`
- Resolve request cho Airflow DAG.

#### `resolve_source_task(request_payload)`
- Task resolve source files.

#### `parse_chunk_task(request_payload, source_payload)`
- Task chunk document.

#### `index_task(request_payload, parse_payload)`
- Task embed + index.

#### `persist_summary_task(request_payload, source_payload, parse_payload, index_payload)`
- Task luu summary ingestion.

#### `emit_summary_metrics(summary_payload)`
- Log ket qua ingestion.

---

### 3.33 `schemas/domain/retrieval.py`

#### `class SearchArgs`
- Schema cho tool `search_docs`.
- Gom `query`, `top_k`, `with_score`.

---

### 3.34 `constants/enum.py`

#### `class LLMModel`
- Enum ten model, gom embedding va chat model.

#### `class LLMProvider`
- Enum provider LLM.

---

### 3.35 `constants/prompt.py`

#### `temp_userinput`
- Prompt template cho phase first-call, co tool search docs.

#### `temp_rag`
- Prompt template cho final RAG answer, co context va chat history.

---

### 3.36 `cache/semantic_cache.py`

#### `class SemanticCacheLLMs`
- Semantic cache wrapper cho LLM calls.

#### `_get_context_str(...)`
- Tao context string de hash/cache.

#### `_handle_rest_cache_hit(hit)`
- Xu ly cache hit cho REST generation.

#### `cache(namespace)`
- Decorator cache cho async/sync function.

---

### 3.37 `cache/standard_cache.py`

#### `class UUIDEncoder`
- JSON encoder cho UUID.

#### `class StandardCache`
- Cache luu/lay ket qua goi function.

#### `_cache_logic(...)`
- Core cache engine.

#### `cache(ttl=..., validatedModel=None)`
- Decorator cache.

#### `_store_result(...)`, `set_key(...)`, `remove_key(...)`, `serialize(...)`, `deserialize(...)`, `list_keys(...)`
- Helpers quan ly cache.

---

### 3.38 `indexing/indexing_config.py`

#### `class ChromaConfig`
- Config don gian cho collection va persist directory.

---

### 3.39 `indexing/embedding_factory.py`

#### `class EmbeddingFactory`
- Tao `SentenceTransformerEmbeddingAdapter` tu model name.

#### `create()`
- Tra ve adapter embedding.

---

### 3.40 `indexing/chroma_factory.py`

#### `class ChromaFactory`
- Factory compatibility cho collection Chroma.

#### `create(collection_name, persist_directory)`
- Lay collection neu co, khong co thi tao moi.

---

### 3.41 `indexing/document_id.py`

#### `generate_document_ids(documents)`
- Tao list UUID cho document.

---

### 3.42 `infrastructure/embeddings/__init__.py`, `infrastructure/adapters/__init__.py`, `application/__init__.py`, `services/__init__.py`, `services/domain/__init__.py`, `services/domain/generator/__init__.py`, `schemas/__init__.py`, `schemas/domain/__init__.py`, `domain/__init__.py`, `ingestion/__init__.py`, `utils/__init__.py`

- Cac file nay chu yeu de danh dau package va export namespace.
- Thuong khong chua business logic chinh.

---

### 3.43 `utils/text_processing.py`

#### `deduplicate_chunks(chunks)`
- Loai chunk trung lap theo hash noi dung.

#### `build_context(messages)`
- Gom context tu `ToolMessage` thanh mot chuoi context duy nhat.

#### `is_guardrails_error(response)`
- Kiem tra response co bi guardrails chan hay khong.

---

### 3.44 `utils/logger.py`

#### `get_logger(name)`
- Tao logger chung cho module.

#### `logger`
- Instance logger global cho module hien tai.

---

## 4. Cac file runtime quan trong nhat

Neu chi muon xem nhanh cac diem chinh, uu tien doc:

1. `src/agents/rags/application/use_cases/ingestion_use_case.py`
2. `src/agents/rags/services/application/rag.py`
3. `src/agents/rags/services/domain/generator/rest_api.py`
4. `src/agents/rags/services/domain/generator/sse.py`
5. `src/agents/rags/orchestration/ingestion_entrypoint.py`
6. `src/agents/rags/orchestration/airflow_tasks.py`
7. `src/agents/rags/infrastructure/adapters/qdrant_vector_store_adapter.py`
8. `src/agents/rags/infrastructure/vector_stores/chroma_client.py`

---

## 5. Tinh trang hien tai cua query API

- Core RAG query da co trong `services/application/rag.py`.
- Co REST va SSE generator.
- Nhung API chat public hien tai chua duoc expose ro rang trong FastAPI, nen muon hoi truc tiep tu HTTP thi can noi route vao service nay.

---

## 6. Ghi chu van hanh

- Ingestion hien tai dang uu tien Qdrant, nhung co adapter Chroma cho compat/backward support.
- Chunk cache va summary metadata duoc luu local trong `artifacts/`.
- Langfuse duoc dung de trace session, tool call va response.
- Guardrails co duoc tich hop trong query flow.
