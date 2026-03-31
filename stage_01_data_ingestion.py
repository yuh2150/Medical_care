from src.entity.config_entity import DataIngestionConfig
from src.components.data_ingestion import DataIngestion


if __name__ == "__main__":
    config = DataIngestionConfig()
    ingestion = DataIngestion(config)
    artifact = ingestion.initiate_data_ingestion()
    print(artifact)