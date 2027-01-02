from smartenergy.pipeline.prediction_pipeline import (
    PredictionPipeline
)

from smartenergy.components.feature_engineering import (
    PredictionInput,
    PredictionFeatureConfig
)

from smartenergy.components.waste_detection import WasteDetector

from smartenergy.entity.config_entity import WasteDetectionConfig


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


feature_config = PredictionFeatureConfig(
    night_hours=(22, 23, 0, 1, 2, 3, 4, 5),
    rolling_min_periods=3,
    rolling_window_size=3,
    appliance_category_map=category_map,
    round_digits=None
)


prediction_input = PredictionInput(
    home_id=489,
    appliance_type="Computer",
    reading_datetime="2024-01-01 23:53:00",
    outdoor_temperature=29.6,
    household_size=4,
    season="Winter"
)


prediction_pipeline = PredictionPipeline(
    model_file_path="final_model/model.pkl",
    feature_config=feature_config
)


result = prediction_pipeline.detect_energy_waste(
    prediction_input=prediction_input,
    actual_consumption=0.70,
    save_actual=False
)

print("Actual observation result:")
print(result)


# Independent tests for detection rules.

detector = WasteDetector(
    config=WasteDetectionConfig(),
    model_sha256=prediction_pipeline.model_sha256
)

predicted = result["prediction"]["predicted_energy_kwh"]

history_count = result["prediction"]["history_count"]

threshold, _ = detector.get_threshold("Computer")


# Test 1: Normal consumption

normal_result = detector.detect(
    appliance_type="Computer",
    predicted_consumption=predicted,
    actual_consumption=predicted,
    history_count=history_count
)

assert normal_result["is_anomaly"] is False


# Test 2: Abnormally high consumption

anomaly_result = detector.detect(
    appliance_type="Computer",
    predicted_consumption=predicted,
    actual_consumption=predicted + threshold + 1.0,
    history_count=history_count
)

assert anomaly_result["is_anomaly"] is True


# Test 3: No historical readings

cold_start_result = detector.detect(
    appliance_type="Computer",
    predicted_consumption=predicted,
    actual_consumption=predicted + threshold + 1.0,
    history_count=0
)

assert cold_start_result["is_anomaly"] is None


print("All waste detection rule tests passed.")