from smartenergy.entity.config_entity import TrainingPipelineConfig
from smartenergy.entity.config_entity import DataIngestionConfig
from smartenergy.components.data_ingestion import DataIngestion

if __name__ == "__main__":
    training_pipeline_config = TrainingPipelineConfig()
    data_ingestion_config = DataIngestionConfig(training_pipeline_config)
    data_ingestion = DataIngestion(data_ingestion_config)
    
    data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
    print(data_ingestion_artifact)
