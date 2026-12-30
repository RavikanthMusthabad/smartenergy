"""
Data transformation converts validated data into a suitable numerical representation for machine learning models.
Before transforming any feature, we must answer three questions:
- Does this feature contain useful information for prediction?
- Is it already in a format the ML model can understand?
- Does its numerical scale or representation create problems for the model?
"""
import numpy as np
import pandas as pd
import os, sys
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler 
from sklearn.pipeline import Pipeline
from smartenergy.entity.config_entity import DataTransformationConfig
from smartenergy.entity.artifact_entity import DataValidationArtifact, DataTransformationArtifact
from smartenergy.constants import training_pipeline
from smartenergy.utils.main_utils.utils import save_numpy_array_data, read_yaml_file, save_object
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.logging.logger import logging

class DataTranformation:
    def __init__(self, data_validation_artifact: DataValidationArtifact, data_transformation_config: DataTransformationConfig):
        try:
            self.data_validation_artifact = data_validation_artifact
            self.data_transformation_config = data_transformation_config
            self.schema = read_yaml_file(self.data_transformation_config.schema_file_path)
        except Exception as e:
            raise SmartEnergyException(e,sys)

    def read_data(self) -> pd.DataFrame:
        try:
            logging.info(f"Reading datasets for data transformation from {self.data_validation_artifact.valid_train_file_path} and {self.data_validation_artifact.valid_test_file_path}")
            train_df = pd.read_csv(self.data_validation_artifact.valid_train_file_path)
            test_df = pd.read_csv(self.data_validation_artifact.valid_test_file_path)

            if train_df.empty:
                raise ValueError(f"Loaded Train DataFrame is empty: {self.data_validation_artifact.valid_train_file_path}")
            logging.info(f"Train Data loaded successfully with shape: {train_df.shape} for transformation.")

            if test_df.empty:
                raise ValueError(f"Loaded Test DataFrame is empty: {self.data_validation_artifact.valid_test_file_path}")
            logging.info(f"Test Data loaded successfully with shape: {test_df.shape} for transformation.")

            return train_df, test_df
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def get_data_transformer_object(self) -> ColumnTransformer:
        try:
            logging.info("Data transformer construction initiated.")

            numerical_features = self.schema["numerical_columns"]
            categorical_features = self.schema["categorical_columns"]
            drop_features = self.data_transformation_config.drop_columns
            passthrough_features = self.data_transformation_config.passthrough_columns

            numerical_features = [feature for feature in numerical_features if feature not in (drop_features + passthrough_features)]
            categorical_features = [feature for feature in categorical_features if feature not in (drop_features + passthrough_features)]

            logging.info(f"Applying Scalling to {numerical_features}.")
            logging.info(f"Applying OHE to {categorical_features}")
            logging.info(f"Passthrough features: {passthrough_features}")

            feature_present_in_both_num_and_cat = False
            if set(numerical_features).intersection(set(categorical_features)):
                feature_present_in_both_num_and_cat = True

            if feature_present_in_both_num_and_cat:
                logging.error("Overlapping numerical and categorical features detected.")
                raise ValueError("Feature groups must not overlap.")

            target_column = self.schema["target_column"]
            target_column_present = False
            if target_column in (numerical_features + categorical_features + passthrough_features):
                target_column_present = True

            if target_column_present:
                logging.error("Target column detected in transformation features.")
                raise ValueError("Target leakage detected.")

            passthrough_feature_present_in_drop = False
            if set(drop_features).intersection(set(passthrough_features)):
                passthrough_feature_present_in_drop = True

            if passthrough_feature_present_in_drop:
                logging.error("Excluded features detected in passthrough features.")
                raise ValueError("Invalid passthrough configuration.")

            if not feature_present_in_both_num_and_cat and not target_column_present and not passthrough_feature_present_in_drop:
                preprocessor = ColumnTransformer(
                    transformers=[
                        ("scaler", StandardScaler(), numerical_features),
                        ("OHE", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
                        ("pass", "passthrough", passthrough_features),
                    ],
                    remainder="drop"
                )
            logging.info("Data transformer object constructed successfully.")
            return preprocessor
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            validation_status = self.data_validation_artifact.validation_status
            if not validation_status:
                raise Exception("Validation failed.")
            logging.info("Data transformation initiated.")
            train_df, test_df = self.read_data()

            X_train = pd.DataFrame(train_df)
            X_train = X_train.drop(labels=["Energy_Consumption(kWh)"], axis=1)
            y_train = train_df["Energy_Consumption(kWh)"]
            X_test = pd.DataFrame(test_df)
            X_test = X_test.drop(labels=["Energy_Consumption(kWh)"], axis=1)
            y_test = test_df["Energy_Consumption(kWh)"]
            logging.info("Independent and dependent variables separated successfully.")

            preprocessor = self.get_data_transformer_object()
            logging.info("Fitting preprocessor on training dataset.")
            X_train_transformed = preprocessor.fit_transform(X_train)
            logging.info("Transforming testing dataset using fitted preprocessor.")
            X_test_transformed = preprocessor.transform(X_test)

            train_transformed = np.c_[X_train_transformed, y_train]
            test_transformed = np.c_[X_test_transformed, y_test]

            save_numpy_array_data(self.data_transformation_config.transformed_train_file_path, train_transformed)
            save_numpy_array_data(self.data_transformation_config.transformed_test_file_path, test_transformed)
            save_object(self.data_transformation_config.transformed_object_file_path, preprocessor)
            logging.info("Transformed datasets and preprocessor saved successfully.")

            logging.info("Data transformation completed successfully.")
            data_transformation_artifact = DataTransformationArtifact(self.data_transformation_config.transformed_train_file_path, self.data_transformation_config.transformed_test_file_path, self.data_transformation_config.transformed_object_file_path)
            return data_transformation_artifact
        except Exception as e:
            raise SmartEnergyException(e, sys)
