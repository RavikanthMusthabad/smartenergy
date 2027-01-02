import os
import sys
import math
import pickle

import pandas as pd

from smartenergy.entity.config_entity import DatabaseConfig
from smartenergy.logging.logger import logging
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.utils.main_utils.database_utils import (
    get_appliance_history,
    get_first_household_size
)
from smartenergy.components.feature_engineering import (
    PredictionInput,
    PredictionFeatureConfig,
    validate_prediction_input,
    build_prediction_dataframe
)
import hashlib
from smartenergy.components.waste_detection import WasteDetector
from smartenergy.entity.config_entity import WasteDetectionConfig
from smartenergy.utils.main_utils.database_utils import insert_actual_reading

class PredictionPipeline:
    def __init__(self, model_file_path: str, feature_config: PredictionFeatureConfig):

        self.database_config = DatabaseConfig()
        self.model_file_path = model_file_path
        self.feature_config = feature_config

        if not os.path.isfile(
            self.database_config.database_file_path
        ):
            raise FileNotFoundError(
                "Historical database is not initialized."
            )

        if self.feature_config.rolling_window_size != 3:
            raise ValueError(
                "Rolling window size must match the trained model."
            )

        if not (
            1 <= self.feature_config.rolling_min_periods <= 3
        ):
            raise ValueError("Invalid rolling minimum periods.")

        self.model = self.load_trained_model()

        self.expected_columns = list(
            self.model.feature_names_in_
        )


    def load_trained_model(self):
        try:
            logging.info("Loading trained model pipeline.")

            if not os.path.isfile(self.model_file_path):
                raise FileNotFoundError(
                    f"Model not found: {self.model_file_path}"
                )

            with open(self.model_file_path, "rb") as file:
                model_bytes = file.read()

            self.model_sha256 = hashlib.sha256(model_bytes).hexdigest()

            model = pickle.loads(model_bytes)

            if not hasattr(model, "predict"):
                raise TypeError(
                    "Loaded object does not support prediction."
                )

            if not hasattr(model, "feature_names_in_"):
                raise ValueError(
                    "Model input feature names are unavailable."
                )

            logging.info("Trained model pipeline loaded successfully.")

            return model

        except Exception as e:
            raise SmartEnergyException(e, sys) from e


    def prepare_prediction_data(self, prediction_input: PredictionInput) -> tuple[pd.DataFrame, int]:

        validate_prediction_input(prediction_input)

        history = get_appliance_history(
            database_config=self.database_config,
            home_id=prediction_input.home_id,
            appliance_type=prediction_input.appliance_type,
            reading_datetime=prediction_input.reading_datetime
        )

        first_household_size = get_first_household_size(
            database_config=self.database_config,
            home_id=prediction_input.home_id,
            reading_datetime=prediction_input.reading_datetime
        )

        dataframe = build_prediction_dataframe(
            prediction_input=prediction_input,
            history=history,
            first_household_size=first_household_size,
            expected_columns=self.expected_columns,
            feature_config=self.feature_config
        )

        logging.info("Prediction input DataFrame prepared.")

        return dataframe, len(history)
    
    def predict(self, prediction_input: PredictionInput) -> dict:

        try:
            logging.info("Energy consumption prediction initiated.")

            dataframe, history_count = (
                self.prepare_prediction_data(prediction_input)
            )

            raw_prediction = float(
                self.model.predict(dataframe)[0]
            )

            if not math.isfinite(raw_prediction):
                raise ValueError("Model returned an invalid prediction.")

            predicted_consumption = max(0.0, raw_prediction)

            warnings = []

            if history_count == 0:
                warnings.append(
                    "No historical appliance readings available."
                )

            elif history_count < 3:
                warnings.append(
                    "Limited historical consumption records."
                )

            if raw_prediction < 0:
                warnings.append(
                    "Negative model prediction adjusted to zero."
                )

            result = {
                "home_id": prediction_input.home_id,
                "appliance_type": prediction_input.appliance_type,

                "predicted_energy_kwh": predicted_consumption,
                "raw_model_prediction_kwh": raw_prediction,

                "history_count": history_count,
                "warnings": warnings
            }

            logging.info("Energy consumption prediction completed.")

            return result

        except Exception as e:
            logging.exception("Prediction pipeline failed.")
            raise SmartEnergyException(e, sys) from e

    def detect_energy_waste(
        self,
        prediction_input: PredictionInput,
        actual_consumption: float,
        save_actual: bool = False
    ) -> dict:

        try:
            logging.info("Energy waste detection pipeline initiated.")

            waste_detector = WasteDetector(
                config=WasteDetectionConfig(),
                model_sha256=self.model_sha256
            )

            prediction_result = self.predict(
                prediction_input
            )

            waste_result = waste_detector.detect(

                appliance_type=prediction_input.appliance_type,

                predicted_consumption=prediction_result[
                    "predicted_energy_kwh"
                ],

                actual_consumption=actual_consumption,

                history_count=prediction_result[
                    "history_count"
                ]
            )

            actual_reading_saved = None

            if save_actual:

                actual_reading_saved = insert_actual_reading(

                    database_config=self.database_config,

                    prediction_input=prediction_input,

                    actual_consumption=actual_consumption
                )

            result = {
                "prediction": prediction_result,

                "waste_detection": waste_result,

                "actual_reading_saved": actual_reading_saved
            }

            logging.info(
                "Energy waste detection pipeline completed."
            )

            return result

        except Exception as e:
            logging.exception("Energy waste detection pipeline failed.")
            raise SmartEnergyException(e, sys) from e