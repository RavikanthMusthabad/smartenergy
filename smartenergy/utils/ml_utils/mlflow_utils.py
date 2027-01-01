import mlflow
import sys
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.logging.logger import logging
from smartenergy.constants import training_pipeline

def initialize_mlflow() -> bool:
    try:
        logging.info("MLflow initialization initiated.")
        ml_flow_tracking_enabled = training_pipeline.MLFLOW_TRACKING_ENABLED
        if not ml_flow_tracking_enabled:
            logging.info("MLflow tracking is disabled.")
            return False
        
        mlflow.set_tracking_uri(training_pipeline.MLFLOW_TRACKING_URI)
        logging.info("MLflow tracking URI configured successfully.")
        mlflow.set_experiment(training_pipeline.MLFLOW_EXPERIMENT_NAME)
        logging.info("MLflow experiment initialized successfully.")

        return True
    except Exception as e:
        raise SmartEnergyException(e, sys)

def log_model_experiment(model_name:str, parameters:str, metrics:dict, tags:dict) -> bool:
    try:
        logging.info(f"MLflow experiment logging initiated for {model_name}.")
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(parameters)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags)
        logging.info(f"MLflow experiment logged successfully for {model_name}.")
        return True
    except Exception as e:
        logging.exception(f"MLflow experiment logging failed for {model_name}.")
        return False