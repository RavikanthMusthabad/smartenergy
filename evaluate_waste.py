import argparse
import hashlib
import pickle
import yaml
import numpy as np
import pandas as pd

from pathlib import Path

from smartenergy.entity.config_entity import WasteDetectionConfig

from smartenergy.components.waste_detection import WasteDetector


def evaluate_waste_alerts(
    test_file_path: str,
    report_file_path: str = "reports/waste_alert_evaluation.yaml"
) -> dict:

    config = WasteDetectionConfig()

    model_bytes = Path(config.model_file_path).read_bytes()

    model_sha256 = hashlib.sha256(
        model_bytes
    ).hexdigest()

    model = pickle.loads(model_bytes)

    detector = WasteDetector(
        config=config,
        model_sha256=model_sha256
    )

    dataframe = pd.read_csv(test_file_path)

    expected_columns = list(model.feature_names_in_)

    target_column = "Energy_Consumption(kWh)"

    required_columns = set(expected_columns) | {
        target_column,
        "Appliance_Type",
        "History_Count"
    }

    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing evaluation columns: {missing_columns}"
        )

    if target_column in expected_columns:
        raise ValueError("Target leakage detected.")

    X_test = dataframe[expected_columns]

    actual = pd.to_numeric(
        dataframe[target_column],
        errors="raise"
    )

    history_counts = pd.to_numeric(
        dataframe["History_Count"],
        errors="raise"
    )

    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("Invalid actual consumption values.")

    if (
        not np.isfinite(history_counts).all()
        or (history_counts < 0).any()
        or (history_counts % 1 != 0).any()
    ):
        raise ValueError("Invalid history counts.")

    predicted = np.asarray(
        model.predict(X_test),
        dtype=float
    ).reshape(-1)

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid model predictions.")

    predicted = np.maximum(predicted, 0.0)

    dataframe["Predicted"] = predicted

    dataframe["Residual"] = actual - predicted

    thresholds = {
        appliance: detector.get_threshold(appliance)[0]
        for appliance in dataframe["Appliance_Type"].unique()
    }

    dataframe["Threshold"] = (
        dataframe["Appliance_Type"].map(thresholds)
    )

    dataframe["Upper_Limit"] = (
        dataframe["Predicted"] + dataframe["Threshold"]
    )

    minimum_history = detector.threshold_report[
        "min_history_count"
    ]

    dataframe["Eligible"] = history_counts >= minimum_history

    dataframe["Anomaly"] = (
        dataframe["Eligible"]
        & (actual > dataframe["Upper_Limit"])
    )

    def summarize(group):

        eligible_count = int(group["Eligible"].sum())

        alert_count = int(group["Anomaly"].sum())

        total_count = len(group)

        return {
            "total_readings": total_count,

            "eligible_readings": eligible_count,

            "insufficient_history": (
                total_count - eligible_count
            ),

            "anomaly_alerts": alert_count,

            "alert_rate_percent": (
                100 * alert_count / eligible_count
                if eligible_count > 0
                else None
            )
        }

    report = {

        "model_sha256": model_sha256,

        "overall": summarize(dataframe),

        "appliance_wise": {
            str(appliance): summarize(group)

            for appliance, group in dataframe.groupby(
                "Appliance_Type"
            )
        }
    }

    report_path = Path(report_file_path)

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with report_path.open("w", encoding="utf-8") as file:

        yaml.safe_dump(
            report,
            file,
            sort_keys=False
        )

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("test_file_path")

    args = parser.parse_args()

    result = evaluate_waste_alerts(
        test_file_path=args.test_file_path
    )

    print(yaml.safe_dump(result, sort_keys=False))