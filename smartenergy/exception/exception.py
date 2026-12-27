"""
Python already provides built-in exceptions. However, in a modular ML project, custom exceptions help us consistently identify:
- Which file caused the error.
- Which line caused the error.
- What went wrong.
- Where the pipeline failed.
This makes debugging easier across multiple components.
"""
import sys
from smartenergy.logging.logger import logging

class SmartEnergyException(Exception):
    def __init__(self, error_message, error_details:sys):
        self.error_message = error_message
        #(exception_type, exception_value, traceback_object)
        _, _, exc_tb = error_details.exc_info()
        self.line_no = exc_tb.tb_lineno
        self.file_name = exc_tb.tb_frame.f_code.co_filename


    def __str__(self):
        return "Error occured in python script name [{0}] line number [{1}] error message[{2}]".format(self.file_name, self.lineno, str(self.error_message))