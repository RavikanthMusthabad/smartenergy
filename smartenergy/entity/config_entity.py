"""
A configuration entity is a class that organizes settings, file paths and parameters required by a particular pipeline component.
- Constants: Store fixed values.
- Configuration entity: Uses those values to construct execution-specific settings.
- Component: Uses those settings to perform its operations.
"""
from datetime import datetime
import os
from smartenergy.constants import training_pipeline

#Manage common configurations shared across the entire training pipeline.
class TrainingPipelineConfig:
    def __init__(self, timestamp= datetime.now()):
        timestamp = timestamp.strftime("%d_%m_%Y_%H_%M_%S")
        self.pipeline_name = training_pipeline.PIPELINE_NAME
        self.artifact_name = training_pipeline.ARTIFACT_DIR
        self.artifact_dir = os.path.join(self.artifact_name, timestamp)
        self.timestamp = timestamp

#Manage all configurations specifically required for data ingestion.
class DataIngestionConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_ingestion_dir: str = os.path.join(training_pipeline_config.artifact_dir, training_pipeline.DATA_INGESTION_DIR_NAME)
        self.source_file_path : str = r"Energy_Data\home_energy_consumption_cleaned.csv"
        self.feature_store_file_path : str = os.path.join(self.data_ingestion_dir, training_pipeline.DATA_INGESTION_FEATURE_STORE_DIR,training_pipeline.FILE_NAME)
        self.training_file_path : str = os.path.join(self.data_ingestion_dir, training_pipeline.DATA_INGESTION_INGESTED_DIR, training_pipeline.TRAIN_FILE_NAME)
        self.test_file_path : str = os.path.join(self.data_ingestion_dir, training_pipeline.DATA_INGESTION_INGESTED_DIR, training_pipeline.TEST_FILE_NAME)
        self.train_test_split_ratio = training_pipeline.DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO

#Manage all configurations specifically required for data validation.
class DataValidationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_validation_dir: str = os.path.join(training_pipeline_config.artifact_dir, training_pipeline.DATA_VALIDATION_DIR_NAME)
        self.data_validation_valid_dir: str = os.path.join(self.data_validation_dir, training_pipeline.DATA_VALIDATION_VALID_DIR)
        self.data_validation_invalid_dir: str = os.path.join(self.data_validation_dir, training_pipeline.DATA_VALIDATION_INVALID_DIR)
        self.valid_train_file_path: str = os.path.join(self.data_validation_valid_dir, training_pipeline.TRAIN_FILE_NAME)
        self.valid_test_file_path: str = os.path.join(self.data_validation_valid_dir, training_pipeline.TEST_FILE_NAME)
        self.invalid_train_file_path: str = os.path.join(self.data_validation_invalid_dir, training_pipeline.TRAIN_FILE_NAME)
        self.invalid_test_file_path: str = os.path.join(self.data_validation_invalid_dir, training_pipeline.TEST_FILE_NAME)
        self.drift_report_file_path: str = os.path.join(self.data_validation_dir, training_pipeline.DATA_VALIDATION_DRIFT_REPORT_DIR, training_pipeline.DATA_VALIDATION_DRIFT_REPORT_FILE)
        self.schema_file_path: str = os.path.join(training_pipeline.SCHEMA_FILE_PATH)
        self.drift_threshold: str = training_pipeline.DATA_VALIDATION_DRIFT_THRESHOLD

#Manage all configurations specifically required for data transformation.
class DataTransformationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_transformation_dir: str = os.path.join(training_pipeline_config.artifact_dir, training_pipeline.DATA_TRANSFORMATION_DIR_NAME)
        self.schema_file_path : str = os.path.join(training_pipeline.SCHEMA_FILE_PATH)
        self.transformed_train_file_path: str = os.path.join(self.data_transformation_dir, training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR, training_pipeline.DATA_TRANSFORMATION_TRAIN_FILE_NAME)
        self.transformed_test_file_path: str = os.path.join(self.data_transformation_dir, training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR, training_pipeline.DATA_TRANSFORMATION_TEST_FILE_NAME)
        self.transformed_object_file_path: str = os.path.join(self.data_transformation_dir, training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR, training_pipeline.PREPROCESSING_OBJECT_FILE_NAME)
        self.drop_columns: list = training_pipeline.DATA_TRANSFORMATION_DROP_COLUMNS
        self.passthrough_columns: list = training_pipeline.DATA_TRANSFORMATION_PASSTHROUGH_COLUMNS


class ModelTrainerConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.model_trainer_dir = os.path.join(training_pipeline_config.artifact_dir, training_pipeline.MODEL_TRAINER_DIR_NAME)
        self.trained_model_file_path = os.path.join(self.model_trainer_dir, training_pipeline.MODEL_TRAINER_TRAINED_MODEL_DIR, training_pipeline.MODEL_FILE_NAME)
        self.model_report_file_path = os.path.join(self.model_trainer_dir, training_pipeline.MODEL_TRAINER_REPORT_DIR, training_pipeline.MODEL_TRAINER_REPORT_FILE_NAME)
        self.cv_splits = training_pipeline.MODEL_TRAINER_CV_SPLITS
        self.scoring = training_pipeline.MODEL_TRAINER_SCORING
        self.random_state = training_pipeline.MODEL_TRAINER_RANDOM_STATE

class DatabaseConfig:
    def __init__(self):
        self.database_dir = os.path.join(os.getcwd(), training_pipeline.DATABASE_DIR_NAME)
        self.database_file_path = os.path.join(self.database_dir,training_pipeline.DATABASE_FILE_NAME)
        self.table_name = training_pipeline.ENERGY_HISTORY_TABLE_NAME

class WasteDetectionConfig:
    def __init__(self):
        self.final_model_dir = os.path.join( os.getcwd(), training_pipeline.FINAL_MODEL_DIR_NAME)
        self.model_file_path = os.path.join( self.final_model_dir, training_pipeline.FINAL_MODEL_FILE_NAME)
        self.threshold_file_path = os.path.join(self.final_model_dir, training_pipeline.WASTE_THRESHOLD_FILE_NAME)
        self.residual_quantile = (training_pipeline.WASTE_RESIDUAL_QUANTILE)
        self.cv_splits = training_pipeline.WASTE_CV_SPLITS
        self.min_appliance_samples = (training_pipeline.WASTE_MIN_APPLIANCE_SAMPLES)
        self.min_history_count = (training_pipeline.WASTE_MIN_HISTORY_COUNT)