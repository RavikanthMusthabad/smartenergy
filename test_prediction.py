from smartenergy.pipeline.prediction_pipeline import (
    PredictionPipeline
)

from smartenergy.components.feature_engineering import (
    PredictionInput,
    PredictionFeatureConfig
)


# Example rules only.
# Change them to match the training notebook.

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
    model_file_path= r"final_model/model.pkl",
    feature_config=feature_config
)


result = prediction_pipeline.predict(
    prediction_input
)


dataframe, history_count = (
    prediction_pipeline.prepare_prediction_data(
        prediction_input
    )
)

print(dataframe.T)
print("History Count:", history_count)
print(result)