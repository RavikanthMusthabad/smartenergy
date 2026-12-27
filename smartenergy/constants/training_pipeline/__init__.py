import os
import numpy as np

"""
Defining common constant variable for training pipeline
"""
PIPELINE_NAME : str = "SmartEnergy"
TARGET_COLUMN = "Energy_Consumption(kWh)"
ARTIFACT_DIR: str = "Artifacts"
FILE_NAME : str = r"home_energy_consumption_cleaned.csv"
TRAIN_FILE_NAME : str = "train.csv"
TEST_FILE_NAME : str = "test.csv"
SCHEMA_FILE_PATH = os.path.join("data_schema", "schema.yaml")
MODEL_FILE_NAME = "model.pkl"

""" 
Data Ingestion related constant start with DATA_INGESTION VAR NAME
"""
DATA_INGESTION_DIR_NAME : str = "data_ingestion"
DATA_INGESTION_SOURCE_DIR : str = "Energy_Data"
DATA_INGESTION_FEATURE_STORE_DIR : str = "feature_store"
DATA_INGESTION_INGESTED_DIR : str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO : float = 0.20