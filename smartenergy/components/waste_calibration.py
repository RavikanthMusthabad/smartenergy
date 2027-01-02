import os
import sys
import yaml
import pickle
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

from smartenergy.entity.config_entity import WasteDetectionConfig
from smartenergy.logging.logger import logging
from smartenergy.exception.exception import SmartEnergyException


class WasteCalibration:

    def __init__(self, waste_detection_config: WasteDetectionConfig):

        self.config = waste_detection_config


    def load_model(self):

        model_bytes = Path(
            self.config.model_file_path
        ).read_bytes()

        model_sha256 = hashlib.sha256(
            model_bytes
        ).hexdigest()

        model = pickle.loads(model_bytes)

        return model, model_sha256


    def generate_oof_residuals(
        self,
        dataframe: pd.DataFrame,
        model
    ) -> pd.DataFrame:

        logging.info("Out-of-fold residual generation initiated.")

        target_column = "Energy_Consumption(kWh)"

        expected_columns = list(model.feature_names_in_)

        required_columns = set(expected_columns) | {
            target_column,
            "Datetime",
            "Appliance_Type",
            "History_Count"
        }

        missing_columns = (
            required_columns - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing calibration columns: {missing_columns}"
            )

        if target_column in expected_columns:
            raise ValueError("Target leakage detected.")

        dataframe = dataframe.copy()

        dataframe["Datetime"] = pd.to_datetime(
            dataframe["Datetime"],
            errors="raise"
        )

        if dataframe["Datetime"].isna().any():
            raise ValueError("Missing calibration timestamps.")

        dataframe = dataframe.sort_values(
            "Datetime",
            kind="stable"
        ).reset_index(drop=True)

        X = dataframe[expected_columns]

        y = pd.to_numeric(
            dataframe[target_column],
            errors="raise"
        )

        history_counts = pd.to_numeric(
            dataframe["History_Count"],
            errors="raise"
        )

        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("Invalid energy consumption values.")

        if (
            not np.isfinite(history_counts).all()
            or (history_counts < 0).any()
            or (history_counts % 1 != 0).any()
        ):
            raise ValueError("Invalid history counts.")

        unique_timestamps = (
            dataframe["Datetime"]
            .drop_duplicates()
            .to_numpy()
        )

        time_series_cv = TimeSeriesSplit(
            n_splits=self.config.cv_splits
        )

        residual_dataframes = []

        for fold, (train_indices, val_indices) in enumerate(
            time_series_cv.split(unique_timestamps),
            start=1
        ):

            logging.info(f"Residual calibration fold {fold} started.")

            train_timestamps = unique_timestamps[train_indices]
            val_timestamps = unique_timestamps[val_indices]

            train_mask = dataframe["Datetime"].isin(
                train_timestamps
            )

            val_mask = dataframe["Datetime"].isin(
                val_timestamps
            )

            X_train = X.loc[train_mask]
            y_train = y.loc[train_mask]

            X_val = X.loc[val_mask]
            y_val = y.loc[val_mask]

            fold_model = clone(model)

            fold_model.fit(X_train, y_train)

            predictions = np.asarray(
                fold_model.predict(X_val),
                dtype=float
            ).reshape(-1)

            if not np.isfinite(predictions).all():
                raise ValueError("Invalid calibration predictions.")

            # Match our existing prediction pipeline.
            predictions = np.maximum(predictions, 0.0)

            residuals = (
                y_val.to_numpy() - predictions
            )

            fold_dataframe = pd.DataFrame({

                "appliance_type": dataframe.loc[
                    val_mask, "Appliance_Type"
                ].to_numpy(),

                "reading_datetime": dataframe.loc[
                    val_mask, "Datetime"
                ].to_numpy(),

                "history_count": history_counts.loc[
                    val_mask
                ].to_numpy(),

                "actual_consumption": y_val.to_numpy(),

                "predicted_consumption": predictions,

                "residual": residuals,

                "fold": fold
            })

            residual_dataframes.append(fold_dataframe)

            logging.info(
                f"Fold {fold} completed. "
                f"Residuals generated: {len(fold_dataframe)}"
            )

        residual_dataframe = pd.concat(
            residual_dataframes,
            ignore_index=True
        )

        logging.info(
            f"Total out-of-fold residuals generated: "
            f"{len(residual_dataframe)}"
        )

        return residual_dataframe


    def calculate_thresholds(
        self,
        residual_dataframe: pd.DataFrame,
        model_sha256: str
    ) -> dict:

        logging.info("Waste threshold calculation initiated.")

        quantile = self.config.residual_quantile

        if not 0 < quantile < 1:
            raise ValueError("Invalid residual quantile.")

        eligible_dataframe = residual_dataframe[
            residual_dataframe["history_count"]
            >= self.config.min_history_count
        ]

        if len(eligible_dataframe) < self.config.min_appliance_samples:
            raise ValueError(
                "Insufficient residuals for threshold calibration."
            )

        global_threshold = max(
            0.0,
            float(
                np.quantile(
                    eligible_dataframe["residual"],
                    quantile
                )
            )
        )

        appliance_thresholds = {}

        for appliance, group in eligible_dataframe.groupby(
            "appliance_type"
        ):

            sample_count = len(group)

            if sample_count < self.config.min_appliance_samples:

                logging.warning(
                    f"Insufficient calibration samples for {appliance}. "
                    f"Global threshold will be used."
                )

                continue

            threshold = max(
                0.0,
                float(
                    np.quantile(
                        group["residual"],
                        quantile
                    )
                )
            )

            appliance_thresholds[str(appliance)] = {
                "threshold_kwh": threshold,
                "samples": sample_count
            }

            logging.info(
                f"{appliance} threshold: {threshold:.4f} kWh. "
                f"Calibration samples: {sample_count}"
            )

        threshold_report = {

            "model_sha256": model_sha256,

            "calibration_method": "chronological_oof",

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "residual_quantile": quantile,

            "cv_splits": self.config.cv_splits,

            "min_history_count": self.config.min_history_count,

            "total_calibration_samples": len(
                eligible_dataframe
            ),

            "global": {
                "threshold_kwh": global_threshold,

                "samples": len(eligible_dataframe)
            },

            "appliances": appliance_thresholds
        }

        logging.info("Waste threshold calculation completed.")

        return threshold_report


    def save_thresholds(
        self,
        threshold_report: dict
    ) -> None:

        os.makedirs(
            os.path.dirname(self.config.threshold_file_path),
            exist_ok=True
        )

        current_model_sha256 = hashlib.sha256(
            Path(self.config.model_file_path).read_bytes()
        ).hexdigest()

        if current_model_sha256 != threshold_report["model_sha256"]:
            raise ValueError(
                "Final model changed during calibration. "
                "Recalibration required."
            )

        temporary_path = self.config.threshold_file_path + ".tmp"

        try:
            with open(
                temporary_path,
                "w",
                encoding="utf-8"
            ) as file:

                yaml.safe_dump(
                    threshold_report,
                    file,
                    sort_keys=False
                )

            os.replace(
                temporary_path,
                self.config.threshold_file_path
            )

        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

        logging.info("Waste thresholds saved successfully.")


    def initiate_waste_calibration(
        self,
        train_file_path: str
    ) -> dict:

        try:
            logging.info("Waste calibration initiated.")

            dataframe = pd.read_csv(train_file_path)

            model, model_sha256 = self.load_model()

            residual_dataframe = self.generate_oof_residuals(
                dataframe,
                model
            )

            threshold_report = self.calculate_thresholds(
                residual_dataframe,
                model_sha256
            )

            self.save_thresholds(threshold_report)

            logging.info("Waste calibration completed successfully.")

            return threshold_report

        except Exception as e:
            logging.exception("Waste calibration failed.")
            raise SmartEnergyException(e, sys) from e