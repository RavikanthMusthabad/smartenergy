"""
Data ingestion is the process of collecting data from a source and making it available for subsequent stages of the machine learning pipeline.
"""

import pandas as pd
import numpy as np
import os, sys
from smartenergy.logging.logger import logging
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.entity.config_entity import DataIngestionConfig
from smartenergy.entity.artifact_entity import DataIngestionArtifact
from sklearn.model_selection import train_test_split

class DataIngestion:
    def __init__(self, data_ingestion_config:DataIngestionConfig):
        try:
            self.data_ingestion_config = data_ingestion_config
            logging.info("Data Ingestion Component Initialized.")
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def load_data(self) -> pd.DataFrame:
        try:
            file_path = self.data_ingestion_config.source_file_path
            logging.info(f"Reading dataset from {file_path}")
            dataframe = pd.read_csv(file_path)
            if dataframe.empty:
                raise ValueError(f"Loaded DataFrame is empty: {self.file_path}")
            logging.info(f"Data loaded successfully with shape: {dataframe.shape}")
            return dataframe
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def export_data_into_feature_store(self, dataframe:pd.DataFrame) -> pd.DataFrame:
        try:
            feature_store_file_path = self.data_ingestion_config.feature_store_file_path
            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)
            dataframe.to_csv(feature_store_file_path, index=False, header=True)
            logging.info("Dataset is successfully exported into feature store.")
            return dataframe
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def split_data_into_train_and_test(self, dataframe:pd.DataFrame):
        try:
            train_set, test_set = train_test_split(dataframe, test_size=self.data_ingestion_config.train_test_split_ratio, shuffle=False)
            logging.info("Performed train test split on the dataframe")
            train_df = pd.DataFrame(train_set)
            test_df = pd.DataFrame(test_set)

            if train_df.empty:
                raise ValueError("Train DataFrame is empty.")
            if test_df.empty:
                raise ValueError("Test DataFrame is empty.")
            
            max_train_ts = train_df["Datetime"].max()
            min_test_ts = test_df["Datetime"].min()
            if not (max_train_ts < min_test_ts):
                raise ValueError(f"Temporal leakage detected! max(train)={max_train_ts} is not strictly less than min(test)={min_test_ts}")

            dir_path = os.path.dirname(self.data_ingestion_config.training_file_path)
            os.makedirs(dir_path, exist_ok=True)
            logging.info("Exproting train and test files.")

            train_df.to_csv(self.data_ingestion_config.training_file_path, index=False, header=True)
            test_df.to_csv(self.data_ingestion_config.test_file_path, index=False, header=True)
            logging.info("Exported train and test files.")
            logging.info("Exited split_data_into_train_test method of DataIngestion class")

        except Exception as e:
            raise SmartEnergyException(e, sys)

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            logging.info("Data ingestion initiated.")
            dataframe = self.load_data()
            dataframe_feature_store = self.export_data_into_feature_store(dataframe)
            self.split_data_into_train_and_test(dataframe_feature_store)
            data_ingestion_artifact = DataIngestionArtifact(self.data_ingestion_config.training_file_path, self.data_ingestion_config.test_file_path)
            logging.info("Data ingestion is successfully completed.")
            return data_ingestion_artifact
        except Exception as e:
            raise SmartEnergyException(e, sys)
        
