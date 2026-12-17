"""Compatibility operator entry point; implementation is SCIN-only and training-gated."""

from medical_ai.orchestration.airflow.tasks import run_data_ingestion


class DataIngestionTrainingPipeline:
    def main(self):
        return run_data_ingestion()


if __name__ == "__main__":
    DataIngestionTrainingPipeline().main()
