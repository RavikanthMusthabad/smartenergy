import math
import yaml

from numbers import Integral

from smartenergy.entity.config_entity import WasteDetectionConfig
from smartenergy.logging.logger import logging


class WasteDetector:

    def __init__(
        self,
        config: WasteDetectionConfig,
        model_sha256: str
    ):

        self.config = config

        self.threshold_report = self.load_thresholds()

        if self.threshold_report["model_sha256"] != model_sha256:

            raise ValueError(
                "Waste thresholds do not match the current model. "
                "Recalibration is required."
            )


    def load_thresholds(self) -> dict:

        with open(
            self.config.threshold_file_path,
            "r",
            encoding="utf-8"
        ) as file:

            threshold_report = yaml.safe_load(file)

        if not isinstance(threshold_report, dict):
            raise ValueError("Invalid waste threshold report.")

        return threshold_report


    def get_threshold(
        self,
        appliance_type: str
    ) -> tuple[float, str]:

        appliance_thresholds = self.threshold_report["appliances"]

        if appliance_type in appliance_thresholds:

            threshold = float(
                appliance_thresholds[appliance_type][
                    "threshold_kwh"
                ]
            )

            source = "appliance_specific"

        else:

            threshold = float(
                self.threshold_report["global"][
                    "threshold_kwh"
                ]
            )

            source = "global"

        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Invalid calibrated threshold.")

        return threshold, source


    def generate_recommendations(
        self,
        appliance_type: str
    ) -> list:

        recommendations = {
            "Air Conditioning": [
                "Review thermostat settings.",
                "Check whether doors and windows are closed.",
                "Check air filter maintenance requirements."
            ],

            "Heater": [
                "Review heating duration and thermostat settings.",
                "Check whether heat is escaping from the room."
            ],

            "Fridge": [
                "Check the refrigerator door seals.",
                "Avoid unnecessarily frequent door openings.",
                "Check manufacturer-recommended temperature settings."
            ],

            "Computer": [
                "Enable appropriate power-saving settings.",
                "Review unnecessary idle operating time."
            ],

            "TV": [
                "Avoid leaving the television running when not in use.",
                "Review standby and energy-saving settings."
            ],

            "Lights": [
                "Switch off unnecessary lighting.",
                "Consider energy-efficient lighting."
            ],

            "Washing Machine": [
                "Review washing cycle duration and temperature.",
                "Avoid unnecessary partial-load cycles."
            ],

            "Dishwasher": [
                "Review cycle selection.",
                "Consider running appropriate full loads."
            ],

            "Microwave": [
                "Review cooking duration and power settings."
            ],

            "Oven": [
                "Review preheating time.",
                "Avoid unnecessary extended operation."
            ]
        }

        general_recommendations = [
            "Verify the accuracy of the recorded energy reading.",
            "Check whether unusually high consumption is repeated."
        ]

        return (
            general_recommendations
            + recommendations.get(appliance_type, [])
        )


    def detect(
        self,
        appliance_type: str,
        predicted_consumption: float,
        actual_consumption: float,
        history_count: int
    ) -> dict:

        logging.info("Energy waste detection initiated.")

        predicted_consumption = float(predicted_consumption)
        actual_consumption = float(actual_consumption)

        if (
            not math.isfinite(predicted_consumption)
            or predicted_consumption < 0
        ):
            raise ValueError("Invalid predicted consumption.")

        if (
            not math.isfinite(actual_consumption)
            or actual_consumption < 0
        ):
            raise ValueError("Invalid actual consumption.")

        if (
            isinstance(history_count, bool)
            or not isinstance(history_count, Integral)
            or history_count < 0
        ):
            raise ValueError("Invalid history count.")

        threshold, threshold_source = self.get_threshold(
            appliance_type
        )

        residual = (
            actual_consumption - predicted_consumption
        )

        upper_consumption_limit = (
            predicted_consumption + threshold
        )

        min_history_count = self.threshold_report[
            "min_history_count"
        ]

        recommendations = []

        if history_count < min_history_count:

            status = "Insufficient History"

            is_anomaly = None

            excess_above_limit = None

            recommendations = [
                "Collect more actual consumption readings "
                "before assessing abnormal energy usage."
            ]

        elif actual_consumption > upper_consumption_limit:

            status = "Potential Energy Waste"

            is_anomaly = True

            excess_above_limit = (
                actual_consumption - upper_consumption_limit
            )

            recommendations = self.generate_recommendations(
                appliance_type
            )

        else:
            status = "No High-Consumption Anomaly"
            is_anomaly = False
            excess_above_limit = 0.0

        result = {
            "actual_consumption_kwh": actual_consumption,
            "predicted_consumption_kwh": predicted_consumption,
            "residual_kwh": residual,
            "residual_threshold_kwh": threshold,
            "upper_consumption_limit_kwh": upper_consumption_limit,
            "excess_above_limit_kwh": excess_above_limit,
            "threshold_source": threshold_source,
            "history_count": int(history_count),
            "is_anomaly": is_anomaly,
            "status": status,
            "recommendations": recommendations
        }

        logging.info(
            f"Energy waste detection completed. Status: {status}"
        )

        return result