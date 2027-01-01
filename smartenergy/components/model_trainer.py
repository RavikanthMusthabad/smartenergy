from smartenergy.entity.artifact_entity import DataValidationArtifact, DataTransformationArtifact, ModelTrainerArtifact
from smartenergy.entity.config_entity import ModelTrainerConfig
from smartenergy.logging.logger import logging
from smartenergy.exception.exception import SmartEnergyException
from sklearn.model_selection import TimeSeriesSplit
import pandas as pd
import numpy as np
import sys
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from smartenergy.utils.main_utils.utils import evaluate_models
from dataclasses import asdict
from smartenergy.utils.ml_utils.mlflow_utils import initialize_mlflow, log_model_experiment
from smartenergy.constants import training_pipeline
from smartenergy.utils.main_utils.utils import save_object, write_yaml_file, load_object
from smartenergy.utils.ml_utils.metric.regression_metric import get_regression_score

class ModelTrainer:
    def __init__(self, model_trainer_config: ModelTrainerConfig, data_validation_artifact: DataValidationArtifact, data_transformation_artifact: DataTransformationArtifact):
        try:
            self.model_trainer_config = model_trainer_config
            self.data_validation_artifact = data_validation_artifact
            self.data_transformation_artifact = data_transformation_artifact
        except Exception as e:
            raise SmartEnergyException(e, sys)
        
    @staticmethod
    def read_data(file_path:str) -> pd.DataFrame:
        try:
            logging.info(f"Reading datasets for model training from {file_path}")
            train_df = pd.read_csv(file_path)

            if train_df.empty:
                raise ValueError(f"Loaded Train DataFrame is empty: {file_path}")
            logging.info(f"Train Data loaded successfully with shape: {train_df.shape} for transformation.")

            return train_df
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def get_chronological_cv_splits(self, dataframe:pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]] :
        try:
            no_of_folds = self.model_trainer_config.cv_splits
            timestamps = pd.to_datetime(dataframe["Datetime"], errors="coerce")

            if timestamps.isna().any():
                raise ValueError(f"Column 'Datetime' contains invalid or missing timestamps (NaT).")
            if not timestamps.is_monotonic_increasing:
                raise ValueError(f"Column 'Datetime' must be sorted in chronological order.")

            unique_timestamps = np.sort(timestamps.unique())
            logging.info(f"Extracted {len(unique_timestamps)} unique timestamps from {len(dataframe)} total rows.")

            tscv = TimeSeriesSplit(n_splits=no_of_folds)
            # Initialize list to store index pairs
            cv_splits = []

            # Apply the splitter to unique timestamps
            for fold, (train_time_idx, val_time_idx) in enumerate(tscv.split(unique_timestamps), start=1):
                # Retrieve training and validation timestamps for each fold
                train_timestamps = unique_timestamps[train_time_idx]
                val_timestamps = unique_timestamps[val_time_idx]

                # Map those timestamps back to the original DataFrame's positional row indices
                train_pos_indices = np.flatnonzero(timestamps.isin(train_timestamps).to_numpy())
                val_pos_indices = np.flatnonzero(timestamps.isin(val_timestamps).to_numpy())

                latest_train_ts = train_timestamps.max()
                earliest_val_ts = val_timestamps.min()

                if not (latest_train_ts < earliest_val_ts):
                    raise ValueError(
                        f"Data leakage detected in fold {fold}: "
                        f"latest train ({latest_train_ts}) >= earliest validation ({earliest_val_ts})."
                    )

                # 8. Store each pair of indices as a tuple inside a list
                cv_splits.append((train_pos_indices, val_pos_indices))

                logging.info(
                    f"Fold {fold}/{no_of_folds} | Train rows: {len(train_pos_indices)} "
                    f"(up to {pd.Timestamp(latest_train_ts)}) | "
                    f"Val rows: {len(val_pos_indices)} (from {pd.Timestamp(earliest_val_ts)})"
                )

            logging.info(f"Successfully generated {len(cv_splits)} chronological index pairs.")
            return cv_splits
        except Exception as e:
            raise SmartEnergyException(e, sys)


    def get_models_and_params(self) -> tuple[dict, dict]:
        try:
            random_state = self.model_trainer_config.random_state

            models = {
                "Dummy Regressor": DummyRegressor(),

                "Ridge Regression": Ridge(
                    solver="lsqr",
                    fit_intercept=True,
                    max_iter=2000,
                    tol=0.001,
                ),

                "ElasticNet": ElasticNet(
                    fit_intercept=True,
                    max_iter=3000,
                    tol=0.001,
                    selection="cyclic"
                ),

                "Decision Tree": DecisionTreeRegressor(
                    criterion="squared_error",
                    splitter="best",
                    random_state=random_state
                ),

                "Random Forest": RandomForestRegressor(
                    criterion="squared_error",
                    min_samples_split=10,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    bootstrap=True,
                    random_state=random_state,
                    n_jobs=1
                ),

                "XGBoost": XGBRegressor(
                    objective="reg:squarederror",
                    eval_metric="mae",
                    booster="gbtree",
                    tree_method="hist",
                    subsample=0.8,
                    colsample_bytree=0.8,
                    min_child_weight=5,
                    gamma=0,
                    reg_alpha=0,
                    reg_lambda=1,
                    random_state=random_state,
                    n_jobs=1
                )
            }

            params = {
                "Dummy Regressor": {
                    "regressor__strategy": ["median"]
                },

                "Ridge Regression": {
                    "regressor__alpha": [0.1, 1.0, 10.0]
                },

                "ElasticNet": {
                    "regressor__alpha": [0.001, 0.01],
                    "regressor__l1_ratio": [0.2, 0.8]
                },

                "Decision Tree": {
                    "regressor__max_depth": [6, 12],
                    "regressor__min_samples_leaf": [5, 20]
                },

                "Random Forest": {
                    "regressor__n_estimators": [50, 100],
                    "regressor__max_depth": [8, 15]
                },

                "XGBoost": {
                    "regressor__n_estimators": [100, 200],
                    "regressor__max_depth": [3, 6],
                    "regressor__learning_rate": [0.05, 0.1]
                }
            }

            logging.info(
                f"Initialized {len(models)} regression models: "
                f"{list(models.keys())}"
            )

            logging.info(
                "Hyperparameter search spaces configured successfully."
            )

            return models, params

        except Exception as e:
            raise SmartEnergyException(e, sys) from e
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series, cv_splits: list) -> tuple[dict, str, Pipeline]:
        try:
            logging.info("Model training initiated.")
            preprocessor_obj = load_object(self.data_transformation_artifact.transformed_object_file_path)
            preprocessor = clone(preprocessor_obj)
            logging.info("Preprocessing object loaded and cloned successfully.")
            models, params = self.get_models_and_params()
            logging.info(f"Evaluating {len(models)} regression algorithms.")
            scoring = self.model_trainer_config.scoring
            evaluation_report, best_model_name, best_fitted_pipeline = evaluate_models(X_train, y_train, models, params, preprocessor, cv_splits, scoring)
            logging.info(f"Best performing model: {best_model_name}")
            logging.info("Model selection completed successfully.")

            return evaluation_report, best_model_name, best_fitted_pipeline
        except Exception as e:
            raise SmartEnergyException(e, sys)

    def _make_yaml_safe(self, obj):
            if isinstance(obj, dict):
                return {
                    str(k): self._make_yaml_safe(v)
                    for k, v in obj.items()
                    if not hasattr(v, "fit")  # Excludes Pipeline / model objects
                }
            elif isinstance(obj, (list, tuple)):
                return [self._make_yaml_safe(item) for item in obj]
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
    def track_model_experiments(self, model_report:dict) -> None:
        try:
            logging.info("Model experiment tracking initiated.")
            successful_runs = 0
            failed_runs = 0

            for model in model_report["model_comparison"].keys():
                best_params = model_report["model_comparison"][model]["best_params"]
                metrics = {}
                metrics["cv_mae"] = model_report["model_comparison"][model]["best_score"]
                if model == model_report["best_model_name"]:
                    metrics["train_mae"] = model_report["train_metrics"]["mae"]
                    metrics["train_r2_score"] = model_report["train_metrics"]["r2_score"]
                    metrics["train_rmse"] = model_report["train_metrics"]["rmse"]
                    metrics["test_mae"] = model_report["test_metrics"]["mae"]
                    metrics["test_r2_score"] = model_report["test_metrics"]["r2_score"]
                    metrics["test_rmse"] = model_report["test_metrics"]["rmse"]
                tags = {
                    "model_name": model,
                    "selected_model": str(model == model_report["best_model_name"])
                }
                logging_status = log_model_experiment(model, best_params, metrics, tags)
                if logging_status:
                    successful_runs += 1
                else:
                    failed_runs += 1

            logging.info(
                f"MLflow experiment tracking finished. "
                f"Successful runs: {successful_runs}, "
                f"Failed runs: {failed_runs}."
            )
        except Exception as e:
            logging.exception("Model experiment tracking interrupted.")

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            logging.info("Model trainer initiated.")

            # 1. Verify data validation status
            if not self.data_validation_artifact.validation_status:
                raise ValueError("Data validation failed.")

            # 2. Load validated training dataset
            train_df = self.read_data(
                self.data_validation_artifact.valid_train_file_path
            )

            # 3. Generate chronological cross-validation folds
            cv_splits = self.get_chronological_cv_splits(train_df)

            logging.info(
                f"Generated {len(cv_splits)} chronological CV folds."
            )

            # 4. Retrieve target and excluded columns
            target_column = training_pipeline.TARGET_COLUMN

            drop_columns = list(
                training_pipeline.DATA_TRANSFORMATION_DROP_COLUMNS
            ) + [target_column]

            # 5. Separate training features and target
            X_train = train_df.drop(columns=drop_columns)
            y_train = train_df[target_column]

            logging.info(f"X_train shape: {X_train.shape}")
            logging.info(f"y_train shape: {y_train.shape}")

            # 6. Train and select the best model
            model_report, best_model_name, best_model = self.train_model(
                X_train,
                y_train,
                cv_splits
            )

            best_cv_mae = float(
                model_report[best_model_name]["best_score"]
            )

            best_params = model_report[best_model_name]["best_params"]

            logging.info(f"Best model: {best_model_name}")
            logging.info(f"Best CV MAE: {best_cv_mae:.4f}")
            logging.info(f"Best parameters: {best_params}")

            # 7. Load untouched holdout testing dataset
            test_df = self.read_data(
                self.data_validation_artifact.valid_test_file_path
            )

            X_test = test_df.drop(columns=drop_columns)
            y_test = test_df[target_column]

            logging.info(f"X_test shape: {X_test.shape}")
            logging.info(f"y_test shape: {y_test.shape}")

            # 8. Generate model predictions
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

            # 9. Calculate regression metrics
            train_metric_artifact = get_regression_score(
                y_train.to_numpy(),
                y_train_pred
            )

            test_metric_artifact = get_regression_score(
                y_test.to_numpy(),
                y_test_pred
            )

            logging.info(
                f"Training metrics: {train_metric_artifact}"
            )

            logging.info(
                f"Testing metrics: {test_metric_artifact}"
            )

            # 10. Construct final evaluation report
            evaluation_report = self._make_yaml_safe({
                "best_model_name": best_model_name,
                "best_cv_mae": best_cv_mae,
                "best_model_parameters": best_params,
                "train_metrics": asdict(train_metric_artifact),
                "test_metrics": asdict(test_metric_artifact),
                "model_comparison": model_report
            })

            # 11. Save the trained model pipeline
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            # 12. Save evaluation report
            write_yaml_file(
                file_path=self.model_trainer_config.model_report_file_path,
                content=evaluation_report
            )

            # 13. Generate model trainer artifact
            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path= self.model_trainer_config.trained_model_file_path,
                best_model_name= best_model_name,
                best_cv_mae= best_cv_mae,
                train_metric_artifact= train_metric_artifact,
                test_metric_artifact= test_metric_artifact,
                model_report_file_path= self.model_trainer_config.model_report_file_path
            )

            logging.info("Model training completed successfully.")

            mlflow_enabled = initialize_mlflow()
            if mlflow_enabled:
                self.track_model_experiments(evaluation_report)

            return model_trainer_artifact

        except Exception as e:
            logging.exception("Model training failed.")
            raise SmartEnergyException(e, sys) from e

