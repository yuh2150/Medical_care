class TrainingUnavailable(RuntimeError):
    """No reviewed training worker is connected; never issue a fictional job receipt."""


def trigger_training_job(reason: str | None = None) -> dict:
    raise TrainingUnavailable("Training is disabled; use the separately reviewed offline pipeline.")
