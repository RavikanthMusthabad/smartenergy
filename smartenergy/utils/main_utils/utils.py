"""
Utility functions are reusable functions that perform common operations across multiple project components. Instead of repeatedly writing file-reading and file-writing logic, we implement it once and reuse it wherever required.
"""
import yaml
import os, sys
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.logging.logger import logging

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