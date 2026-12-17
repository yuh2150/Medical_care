"""Compatibility operator entry point; implementation is SCIN-only and training-gated."""

from medical_ai.orchestration.airflow.tasks import run_data_validation


class DataValidationTrainingPipeline:
    def main(self):
        return run_data_validation()


if __name__ == "__main__":
    DataValidationTrainingPipeline().main()
