# AI operator and research scripts

Run from the AI repository root with the locked Python environment. These are AI
pipeline, evaluation, delivery, and research tools; browser acceptance tests live
in `medicalcare-client/scripts/e2e/staging/`.

| Area | Examples |
| --- | --- |
| CI and release | `check_full_ai_ci.py`, `check_delivery.py`, `release_preflight.py`, `smoke_full_ai_image.py`, `export_cpu_requirements.py` |
| Recovery and integrity | `audit_ai_recovery.py`, `check_recovery_safety.py`, `rag_backup_restore.py`, `restore_skin_v2_paths.py`, `validate_skin_v2.py` |
| Skin research | `prepare_skin_dataset.py`, `train_skin_v2.py`, `evaluate_skin_v2.py`, `scin_pipeline.py`, `benchmark_skin_model.py` |
| RAG and knowledge | `collect_knowledge.py`, `synchronize_medical_knowledge.py`, `build_medical_graph.py`, `evaluate_rag_quality*.py`, `verify_live_rag.py` |
| Model and retrieval experiments | `train_biomedical_ner.py`, `train_relation_encoder.py`, `run_relation_development_v3.py`, `benchmark_*`, `evaluate_*` |
| Evidence and documentation | `project_status.py`, `knowledge_graph_status.py`, `build_graduation_inventory.py`, `render_graduation_appendices.py`, `finalize_*` |

Many scripts are manual entry points; absence of an import or CI reference does
not mean they are unused. Versioned benchmarks and development/holdout workflows
serve different purposes and should not be merged just because their names match.
The static `generate_refactor_backlog.py` recreates a historical workbook; it is
not a fresh audit of current readiness.

All 88 Python scripts were retained after dependency and provenance review.
The v1/v2 RAG quality and blinded clinical-review commands now share the loader
in `evaluate_rag_quality.run`; their historical commands and distinct fixture
versions remain available. Offline RAG adapters are maintained in
`medical_ai.rag.evaluation.local_runtime`, so these tools do not import test
modules. Training CLI imports use the canonical ML configuration/artifact types.

Read each script's scope and arguments before executing it. Some scripts train,
download, write stores/status reports, consume holdouts, or run recovery drills.
Do not bulk-run scripts or assume every `--help` invocation is side-effect free.
Use explicit output paths under the repository's `artifacts/` or `.cache/`, rather
than generating databases and reports inside this source directory.

The obsolete local `scripts/mlflow.db` and its two generated summary files were
archived without content changes under `.cache/legacy-scripts-output/`. The database
contained zero runs and the reports referred to a previous checkout location.
They are historical files, not the current project's MLflow acceptance evidence.
