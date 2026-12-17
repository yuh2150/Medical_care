"""Compatibility operator entry point; implementation is SCIN-only and training-gated."""

from medical_ai.orchestration.airflow.tasks import run_data_transformation


class DataTransformationTrainingPipeline:
    def main(self):
        return run_data_transformation()


if __name__ == "__main__":
    DataTransformationTrainingPipeline().main()
