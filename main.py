from smartenergy.entity.config_entity import TrainingPipelineConfig
from smartenergy.entity.config_entity import DataIngestionConfig, DataValidationConfig
from smartenergy.components.data_ingestion import DataIngestion
from smartenergy.components.data_validation import DataValidation
import pandas as pd
from smartenergy.utils.main_utils.utils import read_yaml_file
if __name__ == "__main__":
    training_pipeline_config = TrainingPipelineConfig()
    data_ingestion_config = DataIngestionConfig(training_pipeline_config)
    data_ingestion = DataIngestion(data_ingestion_config)
    
    data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
    print(data_ingestion_artifact)

    data_validation_config = DataValidationConfig(training_pipeline_config)
    data_validation = DataValidation(data_ingestion_artifact, data_validation_config)
    data_validation_artifact = data_validation.initiate_data_validation()
    print(data_validation_artifact)
    