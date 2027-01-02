import math
import pandas as pd

from dataclasses import dataclass
from numbers import Integral

from smartenergy.logging.logger import logging


ALLOWED_APPLIANCES = (
    "Air Conditioning",
    "Computer",
    "Dishwasher",
    "Fridge",
    "Heater",
    "Lights",
    "Microwave",
    "Oven",
    "TV",
    "Washing Machine"
)

ALLOWED_SEASONS = (
    "Winter",
    "Spring",
    "Summer",
    "Fall"
)


@dataclass
class PredictionInput:

    home_id: int
    appliance_type: str
    reading_datetime: str
    outdoor_temperature: float
    household_size: int
    season: str


@dataclass
class PredictionFeatureConfig:

    night_hours: tuple[int, ...]
    rolling_min_periods: int
    rolling_window_size: int = 3
    appliance_category_map: dict | None = None
    round_digits: int | None = None


def normalize_datetime(value) -> str:

    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):
        raise ValueError("Invalid reading datetime.")

    if timestamp.tzinfo is not None:
        raise ValueError(
            "Datetime must follow the dataset's timezone convention."
        )

    if timestamp.microsecond or timestamp.nanosecond:
        raise ValueError(
            "Subsecond timestamps are not supported by the current schema."
        )

    return timestamp.strftime("%Y-%m-%d %H:%M:%S")


def validate_prediction_input(prediction_input: PredictionInput) -> None:

    if (
        isinstance(prediction_input.home_id, bool)
        or not isinstance(prediction_input.home_id, Integral)
        or prediction_input.home_id < 1
    ):
        raise ValueError("Home ID must be a positive integer.")

    if prediction_input.appliance_type not in ALLOWED_APPLIANCES:
        raise ValueError("Invalid appliance type.")

    if prediction_input.season not in ALLOWED_SEASONS:
        raise ValueError("Invalid season.")

    if (
        isinstance(prediction_input.household_size, bool)
        or not isinstance(prediction_input.household_size, Integral)
        or prediction_input.household_size < 1
    ):
        raise ValueError("Household size must be a positive integer.")

    if not math.isfinite(float(prediction_input.outdoor_temperature)):
        raise ValueError("Invalid outdoor temperature.")

    normalize_datetime(prediction_input.reading_datetime)


def generate_temporal_features(reading_datetime: str,feature_config: PredictionFeatureConfig) -> dict:

    timestamp = pd.Timestamp(
        normalize_datetime(reading_datetime)
    )

    hour = timestamp.hour
    day_of_week = timestamp.dayofweek

    h = hour + timestamp.minute / 60

    features = {
        "Date": timestamp.normalize(),
        "Time": timestamp.strftime("%H:%M:%S"),
        "Datetime": timestamp,

        "Hour": hour,
        "Day_of_Week": day_of_week,
        "Is_Weekend": int(day_of_week >= 5),
        "Month": timestamp.month,

        "Is_Night": int(
            hour in feature_config.night_hours
        ),

        "Hour_Sin": math.sin(2 * math.pi * h / 24),
        "Hour_Cos": math.cos(2 * math.pi * h / 24)
    }

    return features


def generate_historical_features( history: pd.DataFrame, reading_datetime: str, feature_config: PredictionFeatureConfig) -> dict:

    features = {
        "prev_consumption": 0.0,
        "Time_Since_Last_Reading": 0.0,
        "Historical_Mean": 0.0,
        "Historical_Std": 0.0,
        "Rolling_Mean_3": 0.0,
        "History_Count": len(history)
    }

    if history.empty:
        logging.warning("No historical appliance readings available.")
        return features

    history = history.sort_values("reading_datetime")

    consumption = history["energy_consumption"].astype(float)

    last_timestamp = pd.Timestamp(
        history["reading_datetime"].iloc[-1]
    )

    current_timestamp = pd.Timestamp(
        normalize_datetime(reading_datetime)
    )

    if last_timestamp >= current_timestamp:
        raise ValueError("Historical data contains future or current readings.")

    features["prev_consumption"] = float(
        consumption.iloc[-1]
    )

    features["Historical_Mean"] = float(
        consumption.mean()
    )

    if len(consumption) > 1:
        features["Historical_Std"] = float(
            consumption.std(ddof=1)
        )

    recent_consumption = consumption.tail(
        feature_config.rolling_window_size
    )

    if len(recent_consumption) >= feature_config.rolling_min_periods:
        features["Rolling_Mean_3"] = float(
            recent_consumption.mean()
        )

    features["Time_Since_Last_Reading"] = (
        current_timestamp - last_timestamp
    ).total_seconds() / 3600

    return features


def build_prediction_dataframe(
    prediction_input: PredictionInput,
    history: pd.DataFrame,
    first_household_size: int | None,
    expected_columns: list,
    feature_config: PredictionFeatureConfig
) -> pd.DataFrame:

    validate_prediction_input(prediction_input)

    features = {
        "Home_ID": prediction_input.home_id,

        "Appliance_Type": prediction_input.appliance_type,

        "Outdoor_Temperature(°C)": float(
            prediction_input.outdoor_temperature
        ),

        "Season": prediction_input.season,

        "Household_Size(First Recorded)": (
            first_household_size
            if first_household_size is not None
            else prediction_input.household_size
        ),

        "Household_Size(Original)": prediction_input.household_size
    }

    features.update(
        generate_temporal_features(
            prediction_input.reading_datetime,
            feature_config
        )
    )

    features.update(
        generate_historical_features(
            history,
            prediction_input.reading_datetime,
            feature_config
        )
    )

    if "Appliance_Category" in expected_columns:

        category_map = feature_config.appliance_category_map

        if (
            category_map is None
            or prediction_input.appliance_type not in category_map
        ):
            raise ValueError(
                "Training-time appliance category mapping is required."
            )

        features["Appliance_Category"] = category_map[
            prediction_input.appliance_type
        ]

    if feature_config.round_digits is not None:

        float_features = [
            "Hour_Sin",
            "Hour_Cos",
            "prev_consumption",
            "Time_Since_Last_Reading",
            "Historical_Mean",
            "Historical_Std",
            "Rolling_Mean_3"
        ]

        for feature in float_features:
            features[feature] = round(
                features[feature],
                feature_config.round_digits
            )

    missing_columns = set(expected_columns) - set(features)

    if missing_columns:
        raise ValueError(
            f"Missing prediction features: {missing_columns}"
        )

    dataframe = pd.DataFrame([features])

    return dataframe[expected_columns]

def get_prediction_feature_config() -> PredictionFeatureConfig:

    category_map = {
        "Air Conditioning": "Climate Control",
        "Heater": "Climate Control",
        "Fridge": "Refrigeration",
        "Microwave": "Cooking",
        "Oven": "Cooking",
        "Dishwasher": "Cleaning",
        "Washing Machine": "Cleaning",
        "Lights": "Lighting",
        "TV": "Electronics",
        "Computer": "Electronics"
    }

    return PredictionFeatureConfig(
        night_hours=(22, 23, 0, 1, 2, 3, 4, 5),
        rolling_min_periods=3,
        rolling_window_size=3,
        appliance_category_map=category_map,
        round_digits=None
    )