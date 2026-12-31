"""
Create a reusable function that calculates regression metrics for any trained model and returns a RegressionMetricArtifact object.
"""
import numpy as np
import sys
from smartenergy.entity.artifact_entity import RegressionMetricArtifact
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.logging.logger import logging
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

def get_regression_score(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetricArtifact:
    try:
        if y_true is None or len(y_true) == 0:
            logging.error("y_true is empty.")
            raise ValueError("y_true cannot be None or empty.")
        
        if y_pred is None or len(y_pred) == 0:
            logging.error("y_pred is empty")
            raise ValueError("y_pred cannot be None or empty.")
        
        if not y_true.shape == y_pred.shape:
            logging.error("True and Predict shape is not equal")
            raise ValueError("True and Predict shape is not equal")

        mae = mean_absolute_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        mae = float(mae)
        rmse = float(rmse)
        r2 = float(r2)

        regression_metric_artifact = RegressionMetricArtifact(mae, rmse, r2)
        logging.info(
            f"Regression evaluation completed. "
            f"MAE: {mae:.4f}, "
            f"RMSE: {rmse:.4f}, "
            f"R2 Score: {r2:.4f}"
        )
        return regression_metric_artifact
    except Exception as e:
        raise SmartEnergyException(e, sys)
