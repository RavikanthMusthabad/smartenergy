"""
Utility functions are reusable functions that perform common operations across multiple project components. Instead of repeatedly writing file-reading and file-writing logic, we implement it once and reuse it wherever required.
"""
import yaml
import os, sys
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.logging.logger import logging
import numpy as np
import pickle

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
    except Exception as e:
        raise SmartEnergyException(e, sys)