from smartenergy.entity.config_entity import TrainingPipelineConfig
from smartenergy.entity.config_entity import DataIngestionConfig, DataValidationConfig, DataTransformationConfig, ModelTrainerConfig
from smartenergy.components.data_ingestion import DataIngestion
from smartenergy.components.data_validation import DataValidation       
from smartenergy.components.data_transformation import DataTransformation
from smartenergy.components.model_trainer import ModelTrainer
from smartenergy.entity.artifact_entity import DataIngestionArtifact, DataTransformationArtifact, DataValidationArtifact, ModelTrainerArtifact
from smartenergy.logging.logger import logging
from smartenergy.exception.exception import SmartEnergyException
import sys, os
from smartenergy.constants import training_pipeline
from smartenergy.utils.main_utils.utils import save_final_model

class Training_Pipeline:
    def __init__(self):
        self.training_pipeline_config = TrainingPipelineConfig()

    def start_data_ingestion(self) -> DataIngestionArtifact:
        try:    
            self.data_ingestion_config = DataIngestionConfig(self.training_pipeline_config)
            logging.info("Data Ingestion Started From Training Pipeline.")
            data_ingestion = DataIngestion(self.data_ingestion_config)
            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
            logging.info(f"Data Ingestion completed and artifact: {data_ingestion_artifact}")
            return data_ingestion_artifact
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def start_data_validation(self, data_ingestion_artifact: DataIngestionArtifact) -> DataValidationArtifact:
        try:
            self.data_validation_config = DataValidationConfig(self.training_pipeline_config)
            logging.info("Data Validation Started From Training Pipeline.")
            data_validation = DataValidation(data_ingestion_artifact, self.data_validation_config)
            data_validation_artifact = data_validation.initiate_data_validation()
            logging.info(f"Data Validation completed and artifact: {data_validation_artifact}")
            return data_validation_artifact
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def start_data_transformation(self, data_validation_artifact:DataValidationArtifact) -> DataTransformationArtifact:
        try:
            self.data_transformation_config = DataTransformationConfig(self.training_pipeline_config)
            data_transformation = DataTransformation(data_validation_artifact,self.data_transformation_config)
            logging.info("Data Transformation Started From Training Pipeline.")
            data_transformation_artifact = data_transformation.initiate_data_transformation()
            logging.info(f"Data Transformation completed and artifact: {data_transformation_artifact}")
            return data_transformation_artifact
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def start_model_trainer(self, data_transformation_artifact:DataTransformationArtifact, data_validation_artifact: DataValidationArtifact) -> ModelTrainerArtifact:
        try:
            self.model_trainer_config: ModelTrainerConfig = ModelTrainerConfig(self.training_pipeline_config)

            model_trainer = ModelTrainer(
                model_trainer_config= self.model_trainer_config,
                data_transformation_artifact= data_transformation_artifact,
                data_validation_artifact= data_validation_artifact
            )
            logging.info("Model Training Started From Training Pipeline.")
            model_trainer_artifact = model_trainer.initiate_model_trainer()
            logging.info(f"Model Training completed and artifact: {model_trainer_artifact}")
            return model_trainer_artifact

        except Exception as e:
            raise SmartEnergyException(e, sys)

    def run_pipeline(self) -> ModelTrainerArtifact:
        try:
            logging.info("Training Pipeline Execution Initiated.")

            data_ingestion_artifact=self.start_data_ingestion()
            data_validation_artifact=self.start_data_validation(data_ingestion_artifact=data_ingestion_artifact)
            if not data_validation_artifact.validation_status:
                raise ValueError("Data validation failed. Training pipeline terminated.")
            
            data_transformation_artifact=self.start_data_transformation(data_validation_artifact=data_validation_artifact)
            model_trainer_artifact=self.start_model_trainer(data_transformation_artifact=data_transformation_artifact, data_validation_artifact=data_validation_artifact)
            logging.info("Training Pipeline Execution Completed.")

            final_model_path = os.path.join(
                os.getcwd(),
                training_pipeline.FINAL_MODEL_DIR_NAME,
                training_pipeline.FINAL_MODEL_FILE_NAME
            )           

            save_final_model(
                source_model_path=model_trainer_artifact.trained_model_file_path,
                final_model_path=final_model_path
            )           
            return model_trainer_artifact
        except Exception as e:
            logging.exception("Training pipeline execution failed.")
            raise SmartEnergyException(e,sys)