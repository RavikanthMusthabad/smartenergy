"""
Utility functions are reusable functions that perform common operations across multiple project components. Instead of repeatedly writing file-reading and file-writing logic, we implement it once and reuse it wherever required.
"""
import yaml
import os, sys
import shutil
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.logging.logger import logging
import numpy as np
import pandas as pd
import pickle
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.base import clone


def read_yaml_file(file_path:str) -> dict:
    try:
        with open(file_path, "rb") as file:
            data = yaml.safe_load(file)
        if not isinstance(data, dict):
            raise SmartEnergyException(f"Expected YAML root to be a dictionary, got {type(data).__name__}.")
        return data
    except Exception as e:
        raise SmartEnergyException(e, sys)

def write_yaml_file(file_path: str, content: dict, replace: bool = False) -> None:
    try:
        if replace:
            if os.path.exists(file_path):
                os.remove(file_path)
        os.makedirs(os.path.dirname(file_path),exist_ok=True)
        with open(file_path, 'w') as file:
            yaml.safe_dump(content, file)
    except Exception as e:
        raise SmartEnergyException(e, sys)

# Serialization converts Python data or objects into a format that can be stored permanently and loaded again when required.
def save_numpy_array_data(file_path:str, array: np.ndarray) -> None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file:
            np.save(file, array, allow_pickle=False)
            logging.info(f"NumPy array saved at {file_path}. Shape: {array.shape}")
    except Exception as e:
        raise SmartEnergyException(e, sys)

def load_numpy_array_data(file_path:str) -> np.ndarray:
    try:
        with open(file_path, "rb") as file:
            array = np.load(file, allow_pickle=False)
            logging.info(f"NumPy array loaded from {file_path}. Shape: {array.shape}")
            return array
    except Exception as e:
        raise SmartEnergyException(e, sys)

def save_object(file_path:str, obj:object) -> None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file:
            pickle.dump(obj,file)
            logging.info(f"{type(obj).__name__} saved successfully at {file_path}.")
    except Exception as e:
        raise SmartEnergyException(e, sys)

def load_object(file_path:str) -> object:
    try:
        with open(file_path, "rb") as file:
            obj = pickle.load(file)
            logging.info(f"{type(obj).__name__} loaded successfully from {file_path}.")
            return obj
    except Exception as e:
        raise SmartEnergyException(e, sys)

def save_final_model(source_model_path: str, final_model_path: str) -> None:
    try:
        logging.info("Final model saving initiated.")

        os.makedirs(
            os.path.dirname(final_model_path),
            exist_ok=True
        )

        temporary_path = final_model_path + ".tmp"

        shutil.copy2(
            source_model_path,
            temporary_path
        )

        os.replace(
            temporary_path,
            final_model_path
        )

        logging.info("Final model saved successfully.")

    except Exception as e:
        raise SmartEnergyException(e, sys) from e
    
def evaluate_models(X_train:pd.DataFrame, y_train: pd.Series, models:dict, params: dict, preprocessor:ColumnTransformer, cv_splits: list, scoring: str):
    try:
        logging.info(f"Starting model evaluation across {len(models)} candidate models.")
        evaluation_report = dict()

        for model_name, model in models.items():
            logging.info(f"[{model_name}] Building pipeline and retrieving parameter grid...")
            pipeline = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("regressor", clone(model))
            ])

            param_grid = params.get(model_name, {})
            if not param_grid:
                logging.warning(f"[{model_name}] Empty parameter grid provided; running with default parameters.")

            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv= cv_splits,
                scoring=scoring,
                n_jobs=1,
                refit= True,
                verbose=3
            )

            logging.info(f"[{model_name}] Fitting GridSearchCV...")
            grid_search.fit(X_train, y_train)

            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            best_estimator = grid_search.best_estimator_

            best_mae = -best_score

            evaluation_report[model_name] = {
                "best_params": best_params,
                "best_score" : best_mae,
                "best_estimator" : best_estimator
            }

            logging.info(f"[{model_name}] Completed | Best CV MAE: {best_mae:.4f} | Best Params: {best_params}")

            best_model_name = min(evaluation_report, key=lambda name: evaluation_report[name]["best_score"])
            best_fitted_pipeline = evaluation_report[best_model_name]["best_estimator"]
            best_overall_mae = evaluation_report[best_model_name]["best_score"]

            logging.info(f"Evaluation complete. Selected Best Model: '{best_model_name}' with CV MAE: {best_overall_mae:.4f}")

        return evaluation_report, best_model_name, best_fitted_pipeline
    except Exception as e:
        raise SmartEnergyException(e, sys)