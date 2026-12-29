"""
Data validation ensures that the ingested dataset meets the expected structural and quality requirements before proceeding to feature engineering and model training.
For example, if the energy consumption column contains text instead of numerical values, validation should identify the problem and prevent the pipeline from continuing.
"""

import numpy as np
import pandas as pd
import os, sys
from scipy.stats import ks_2samp, chi2_contingency
from smartenergy.entity.config_entity import DataValidationConfig
from smartenergy.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.logging.logger import logging
from smartenergy.utils.main_utils.utils import read_yaml_file, write_yaml_file
from smartenergy.constants import training_pipeline
from pandas.api.types import (is_integer_dtype,is_float_dtype,is_datetime64_any_dtype)
from datetime import time

class DataValidation:
    def __init__(self, data_ingestion_artifact:DataIngestionArtifact, data_validation_config:DataValidationConfig):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self.schema = read_yaml_file(self.data_validation_config.schema_file_path)
            logging.info("Data validation component initialized.")
        except Exception as e:
            raise SmartEnergyException(e, sys)

    @staticmethod
    def read_data(file_path:str) -> pd.DataFrame:
        try:
            logging.info(f"Reading dataset for data validation from{file_path}")
            dataframe = pd.read_csv(file_path)
            if dataframe.empty:
                raise ValueError(f"Loaded DataFrame is empty: {file_path}")
            logging.info(f"Data loaded successfully with shape: {dataframe.shape} for validation.")
            return dataframe
        except Exception as e:
            raise SmartEnergyException(e,sys)    

    def validate_columns(self,dataframe:pd.DataFrame) -> bool:
        try:
            logging.info("Validation of dataset columns is initiated.")
            required_length = len(self.schema["columns"].keys())
            actual_length = len(dataframe.columns)
            if required_length == actual_length:
                if not set(self.schema["columns"].keys()) == set(dataframe.columns):
                    logging.info(f"Unexpected column {(set(self.schema["columns"].keys())).difference(set(dataframe.columns))} found in dataset.")
                    return False
                else:
                    logging.info("Column validation completed successfully.")
                    return True
            else:
                logging.error(
                    f"Column count mismatch. "
                    f"Expected: {required_length}, Actual: {actual_length}."
                )        
                return False
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def validate_data_types(self, dataframe: pd.DataFrame) -> bool:
        try:
            validation_status = True
            columns = self.schema["columns"]

            for column, expected_type in columns.items():

                series = dataframe[column]
                actual_type = series.dtype
                non_null = series.dropna()

                # Integer validation
                if expected_type in ["int32", "int64"]:
                    is_valid = is_integer_dtype(actual_type)

                # Numerical validation
                elif expected_type == "float64":
                    is_valid = (
                        is_float_dtype(actual_type)
                        or is_integer_dtype(actual_type)
                    )

                # String validation
                elif expected_type == "str":
                    is_valid = non_null.map(
                        lambda value: isinstance(value, str)
                    ).all()

                # Object validation (Time column)
                elif expected_type == "object":
                    is_valid = non_null.map(
                        lambda value: isinstance(value, (str, time))
                    ).all()

                # Datetime validation
                elif expected_type.startswith("datetime64"):

                    if is_datetime64_any_dtype(actual_type):
                        is_valid = True

                    elif non_null.map(
                        lambda value: isinstance(value, str)
                    ).all():
                        converted = pd.to_datetime(
                            non_null, errors="coerce"
                        )

                        is_valid = converted.notna().all()

                    else:
                        is_valid = False

                else:
                    is_valid = False

                if not is_valid:
                    logging.error(
                        f"Data type mismatch for '{column}'. "
                        f"Expected: {expected_type}, "
                        f"Actual: {actual_type}"
                    )
                    validation_status = False

            logging.info(f"Data type validation: {validation_status}")

            return validation_status

        except Exception as e:
            raise SmartEnergyException(e, sys) from e

    def validate_missing_values(self, dataframe: pd.DataFrame) -> bool:
        try:
            nullable_features = self.schema["nullable_columns"]
            missing_value_features = []

            for feature in dataframe.columns:
                missing_count = dataframe[feature].isna().sum()

                if missing_count > 0:
                    missing_value_features.append(feature)
                    logging.info(f"{feature} contains {missing_count} missing values.")

            unexpected_missing = (set(missing_value_features) - set(nullable_features))

            if unexpected_missing:
                logging.error(f"Unexpected missing values in: {unexpected_missing}")
                return False

            logging.info("Missing value validation completed successfully.")
            return True

        except Exception as e:
            raise SmartEnergyException(e, sys) from e

    def validate_duplicates(self, dataframe:pd.DataFrame) -> bool:
        try:
            duplicate_count = dataframe.duplicated().sum()
            if duplicate_count > 0:
                logging.error(
                    f"Duplicate validation failed. "
                    f"Duplicate rows detected: {duplicate_count}."
                )
                return False
            logging.info("Duplicate validation passed. No duplicate rows found.")
            return True
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def validate_column_values(self, dataframe: pd.DataFrame) -> bool:
        try:
            validation_status = True

            allowed_values = self.schema["allowed_values"]
            value_constraints = self.schema["value_constraints"]
            datetime_formats = self.schema["datetime_formats"]

            # Categorical and binary validation
            for feature, allowed in allowed_values.items():

                actual_values = dataframe[feature].dropna().unique()
                unexpected_values = set(actual_values) - set(allowed)

                if unexpected_values:
                    logging.error(
                        f"Unexpected values in {feature}: {unexpected_values}"
                    )
                    validation_status = False

            # Numerical validation
            for feature, constraints in value_constraints.items():

                values = dataframe[feature].dropna()

                if "min" in constraints:
                    if (values < constraints["min"]).any():
                        logging.error(
                            f"{feature} violates minimum constraint. "
                            f"Expected minimum: {constraints['min']}, "
                            f"Actual minimum: {values.min()}."
                        )
                        validation_status = False

                if "max" in constraints:
                    if (values > constraints["max"]).any():
                        logging.error(
                            f"{feature} violates maximum constraint. "
                            f"Expected maximum: {constraints['max']}, "
                            f"Actual maximum: {values.max()}."
                        )
                        validation_status = False

            # Date and time validation
            for feature, expected_format in datetime_formats.items():

                values = dataframe[feature].dropna().astype(str)

                converted = pd.to_datetime(values,format=expected_format,errors="coerce")

                if converted.isna().any():
                    logging.error(
                        f"{feature} contains {converted.isna().sum()} "
                        f"invalid date/time values. "
                        f"Expected format: {expected_format}."
                    )
                    validation_status = False

            logging.info(f"Column value validation: {validation_status}")

            return validation_status

        except Exception as e:
            raise SmartEnergyException(e, sys) from e

    def validate_chronology(self, train_dataframe: pd.DataFrame, test_dataframe: pd.DataFrame) -> bool:
        try:
            if train_dataframe.empty or test_dataframe.empty:
                logging.error(f"Validation failed: One or both DataFrames are empty. train rows: {len(train_dataframe)}, test rows: {len(test_dataframe)}.")
                return False
            
            train_date_time = pd.to_datetime(train_dataframe["Datetime"], errors="coerce")
            test_date_time = pd.to_datetime(test_dataframe["Datetime"], errors="coerce")

            if train_date_time.isna().any() or test_date_time.isna().any():
                logging.error(f"Validation failed: Datetime contains invalid or missing timestamps (train NaTs: {train_date_time.isna().sum()}, test NaTs: {test_date_time.isna().sum()}).")
                return False
            
            if not train_date_time.is_monotonic_increasing:
                logging.error("Datetime Feature in train dataset is not monotonically increasing.")
                return False
            
            if not test_date_time.is_monotonic_increasing:
                logging.error("Datetime Feature in test dataset is not monotonically increasing.")
                return False
            
            if not train_date_time.max() < test_date_time.min():
                logging.error(
                    f"Chronological validation failed. "
                    f"Latest training timestamp: {train_date_time.max()}, "
                    f"Earliest testing timestamp: {test_date_time.min()}."
                )
                return False
            logging.info(
                f"Chronological validation passed. "
                f"Latest training timestamp: {train_date_time.max()}, "
                f"Earliest testing timestamp: {test_date_time.min()}."
            )
            return True
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def detect_dataset_drift(self,train_dataframe: pd.DataFrame,test_dataframe: pd.DataFrame) -> bool:
        try:
            drift_report = {}
            overall_drift = False

            threshold = self.data_validation_config.drift_threshold

            numerical_columns = self.schema["numerical_columns"]
            categorical_columns = self.schema["categorical_columns"]

            features = numerical_columns + categorical_columns

            for feature in features:

                train_values = train_dataframe[feature].dropna()
                test_values = test_dataframe[feature].dropna()

                expected_type = self.schema["columns"][feature]

                # Check categorical and discrete numerical features
                if (
                    feature in categorical_columns
                    or expected_type in ["int32", "int64"]
                    or feature in ["Hour_Sin", "Hour_Cos"]
                ):

                    test_name = "Chi-square"

                    contingency_table = pd.concat(
                        [
                            train_values.value_counts(),
                            test_values.value_counts()
                        ],
                        axis=1
                    ).fillna(0)

                    # No distribution variation
                    if contingency_table.shape[0] == 1:
                        statistic = 0.0
                        p_value = 1.0

                    else:
                        statistic, p_value, _, expected = (
                            chi2_contingency(
                                contingency_table,
                                correction=False
                            )
                        )

                        # Check reliability of Chi-square test
                        if (expected < 5).any():
                            drift_report[feature] = {
                                "test": test_name,
                                "p_value": None,
                                "drift_status": None,
                                "reason": "Insufficient expected frequencies"
                            }

                            logging.warning(
                                f"Drift test inconclusive for {feature}"
                            )
                            continue

                # Check continuous numerical features
                else:

                    test_name = "Kolmogorov-Smirnov"

                    result = ks_2samp(
                        train_values,
                        test_values
                    )

                    statistic = result.statistic
                    p_value = result.pvalue

                # Determine feature-level drift
                drift_status = bool(p_value < threshold)

                if drift_status:
                    overall_drift = True

                    logging.warning(
                        f"Data drift detected in {feature}. "
                        f"P-value: {p_value}"
                    )

                drift_report[feature] = {
                    "test": test_name,
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                    "drift_status": drift_status
                }

            # Save complete drift report
            write_yaml_file(
                file_path=self.data_validation_config.drift_report_file_path,
                content={
                    "threshold": float(threshold),
                    "overall_drift": overall_drift,
                    "features": drift_report
                }
            )

            logging.info(
                f"Overall data drift detected: {overall_drift}"
            )

            return overall_drift

        except Exception as e:
            raise SmartEnergyException(e, sys) from e

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            validation_status = False
            train_df = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(self.data_ingestion_artifact.test_file_path)

            logging.info("Training dataset validation initiated.")

            #training dataset validation
            validate_columns_train = self.validate_columns(train_df)
            if validate_columns_train :
                validate_data_types_train = self.validate_data_types(train_df)
                validate_column_values_train = self.validate_column_values(train_df)
            validate_missing_values_train = self.validate_missing_values(train_df)
            validate_duplicates_train = self.validate_duplicates(train_df)
            

            logging.info("Testing dataset validation initiated.")

            # test dataset validation
            validate_columns_test = self.validate_columns(test_df)
            if validate_columns_test:
                validate_data_types_test = self.validate_data_types(test_df)
                validate_column_values_test = self.validate_column_values(test_df)
            validate_missing_values_test = self.validate_missing_values(test_df)
            validate_duplicates_test = self.validate_duplicates(test_df)
           

            logging.info("Chronological validation initiated.")
            validate_chronology = self.validate_chronology(train_df, test_df)

            result = np.array([validate_columns_train, validate_data_types_train, validate_missing_values_train, validate_duplicates_train, validate_column_values_train,
                    validate_columns_test, validate_data_types_test, validate_missing_values_test, validate_duplicates_test, validate_column_values_test,
                    validate_chronology])
            
            if result.all():
                validation_status = True
                logging.info("Data validation is successfully completed, detecting data drift.")
                data_drift = self.detect_dataset_drift(train_df, test_df)
                os.makedirs(os.path.dirname(self.data_validation_config.valid_train_file_path), exist_ok=True)
                train_df.to_csv(self.data_validation_config.valid_train_file_path, index=False, header=True)
                test_df.to_csv(self.data_validation_config.valid_test_file_path, index=False, header=True)
                logging.info(
                    f"Validated training dataset saved at: "
                    f"{self.data_validation_config.valid_train_file_path}"
                )

                logging.info(
                    f"Validated testing dataset saved at: "
                    f"{self.data_validation_config.valid_test_file_path}"
                )
                data_validation_artifact = DataValidationArtifact(validation_status, self.data_validation_config.valid_train_file_path, self.data_validation_config.valid_test_file_path, None, None, self.data_validation_config.drift_report_file_path)
                return data_validation_artifact
            else:
                validation_status = False
                logging.error("Data validation failed. Dataset pair rejected")
                os.makedirs(os.path.dirname(self.data_validation_config.invalid_test_file_path), exist_ok=True)
                train_df.to_csv(self.data_validation_config.invalid_train_file_path, index=False, header=True)
                test_df.to_csv(self.data_validation_config.invalid_test_file_path, index=False, header=True)
                logging.info(
                    f"Rejected training dataset saved at: "
                    f"{self.data_validation_config.invalid_train_file_path}"
                )

                logging.info(
                    f"Rejected testing dataset saved at: "
                    f"{self.data_validation_config.invalid_test_file_path}"
                )
                data_validation_artifact = DataValidationArtifact(validation_status, None, None, self.data_validation_config.invalid_train_file_path, self.data_validation_config.invalid_test_file_path, None)
                return data_validation_artifact                

        except Exception as e:
            logging.exception("Unexpected failure during data validation.")
            raise SmartEnergyException(e, sys)