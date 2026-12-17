"""Compatibility operator entry point; implementation is SCIN-only and training-gated."""

from medical_ai.orchestration.airflow.tasks import run_model_evaluation


class ModelEvaluationTrainingPipeline:
    def main(self):
        return run_model_evaluation()


if __name__ == "__main__":
    ModelEvaluationTrainingPipeline().main()
