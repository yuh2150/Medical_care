"""Compatibility entry point for the historical ingestion-only command."""
from medical_ai.ml.pipelines.runner import _run_stage as _run_stage
from medical_ai.ml.pipelines.runner import main

if __name__ == "__main__":
    main()
