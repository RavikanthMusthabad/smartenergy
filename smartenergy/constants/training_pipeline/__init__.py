import os
import numpy as np

"""
Defining common constant variable for training pipeline
"""
PIPELINE_NAME : str = "SmartEnergy"
TARGET_COLUMN = "Energy_Consumption(kWh)"
ARTIFACT_DIR: str = "Artifacts"
FILE_NAME : str = "home_energy_consumption_cleaned.csv"
TRAIN_FILE_NAME : str = "train.csv"
TEST_FILE_NAME : str = "test.csv"
SCHEMA_FILE_PATH = os.path.join("data_schema", "schema.yaml")
MODEL_FILE_NAME = "model.pkl"

""" 
Data Ingestion related constants start with DATA_INGESTION VAR NAME
"""
DATA_INGESTION_DIR_NAME : str = "data_ingestion"
DATA_INGESTION_SOURCE_DIR : str = "Energy_Data"
DATA_INGESTION_FEATURE_STORE_DIR : str = "feature_store"
DATA_INGESTION_INGESTED_DIR : str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO : float = 0.20

""" 
Data Validation related constants start with DATA_VALIDATION Var name
"""
DATA_VALIDATION_DIR_NAME = "data_validation"
DATA_VALIDATION_VALID_DIR = "valid"
DATA_VALIDATION_INVALID_DIR = "invalid"
DATA_VALIDATION_DRIFT_REPORT_DIR = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE = "report.yaml"
DATA_VALIDATION_DRIFT_THRESHOLD = 0.05

""" 
Data Transformation related constants start with DATA_TRANSFORMATION Var name
"""
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"
DATA_TRANSFORMATION_TRAIN_FILE_NAME: str = "train.npy"
DATA_TRANSFORMATION_TEST_FILE_NAME: str = "test.npy"
PREPROCESSING_OBJECT_FILE_NAME: str = "preprocessor.pkl"
DATA_TRANSFORMATION_DROP_COLUMNS : list = ["Date", "Time", "Datetime", "Household_Size(Original)"]
DATA_TRANSFORMATION_PASSTHROUGH_COLUMNS : list = ["Is_Weekend", "Is_Night", "Hour_Sin", "Hour_Cos", "Hour", "Month", "Day_of_Week"]

""" 
Model Trainer related constants start with MODEL_TRAINER Var name
"""

MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_NAME: str = "model.pkl"
MODEL_TRAINER_CV_SPLITS : int = 5
MODEL_TRAINER_SCORING : str = "neg_mean_absolute_error"
MODEL_TRAINER_RANDOM_STATE: int = 42
MODEL_TRAINER_REPORT_DIR: str = "evaluation_report"
MODEL_TRAINER_REPORT_FILE_NAME: str = "model_report.yaml"

"""
for MLflow and DagsHub.
"""
MLFLOW_TRACKING_URI: str= "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME: str = "SmartEnergy"
MLFLOW_TRACKING_ENABLED: bool = True

"""
Database related constants
"""
DATABASE_DIR_NAME: str = "database"
DATABASE_FILE_NAME: str = "energy_history.db"
ENERGY_HISTORY_TABLE_NAME: str = "energy_history"
ROLLING_WINDOW_SIZE: int = 3

"""Final model"""
FINAL_MODEL_DIR_NAME = "final_model"
FINAL_MODEL_FILE_NAME = "model.pkl"

"""ENERGY WASTE DETECTION CONSTANTS"""

WASTE_THRESHOLD_FILE_NAME = "waste_thresholds.yaml"
WASTE_RESIDUAL_QUANTILE = 0.95
WASTE_CV_SPLITS = 5
WASTE_MIN_APPLIANCE_SAMPLES = 100
WASTE_MIN_HISTORY_COUNT = 3