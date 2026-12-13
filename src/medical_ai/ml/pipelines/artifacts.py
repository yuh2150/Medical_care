"""Load the shared transformation artifact for training and evaluation."""
from medical_ai.ml.config.configuration import ConfigurationManager
from medical_ai.ml.domain.artifacts import DataTransformationArtifact


def load_transformation_artifact(config_manager: ConfigurationManager) -> DataTransformationArtifact:
    config = config_manager.get_data_transformation_config()
    root_dir = config.root_dir
    return DataTransformationArtifact(
        train_dir=f"{root_dir}/train",
        val_dir=f"{root_dir}/val",
        test_dir=f"{root_dir}/test",
        train_manifest_path=f"{root_dir}/train/manifest.csv",
        val_manifest_path=f"{root_dir}/val/manifest.csv",
        test_manifest_path=f"{root_dir}/test/manifest.csv",
        message="Loaded transformation artifact from disk.",
    )
