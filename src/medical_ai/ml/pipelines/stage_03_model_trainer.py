"""Compatibility operator entry point; implementation is SCIN-only and training-gated."""

from medical_ai.orchestration.airflow.tasks import run_model_training


class ModelTrainerTrainingPipeline:
    def main(self):
        return run_model_training()


if __name__ == "__main__":
    ModelTrainerTrainingPipeline().main()
