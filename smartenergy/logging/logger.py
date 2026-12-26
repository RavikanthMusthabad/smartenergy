"""
Logging is the process of recording events that occur during application execution.
Unlike print(), logging allows us to record timestamps, execution progress, warnings and errors in a permanent file for future investigation.
"""

import logging
from datetime import datetime
import os

LOG_FILE = f"{datetime.now().strftime("%d_%m_%Y_%H_%M_%S")}.log"
LOG_DIR = os.path.join(os.getcwd(), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(LOG_DIR, LOG_FILE)

logging.basicConfig(
    filename = LOG_FILE_PATH,
    format = "[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level = logging.INFO
)