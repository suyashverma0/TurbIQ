"""Custom exception classes with detailed error context."""

import sys
from typing import Optional


def _format_error_message(error: Exception, error_detail: Optional[object] = None) -> str:
    """Format an error message with file name and line number when traceback is available."""
    if error_detail is None:
        _, _, exc_tb = sys.exc_info()
    else:
        _, _, exc_tb = error_detail.exc_info()  # type: ignore[attr-defined]

    if exc_tb is not None:
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
        return f"Error in [{file_name}] at line [{line_number}]: {error}"
    return str(error)


class PredictiveMaintenanceException(Exception):
    """Base exception for the NASA Predictive Maintenance project."""

    def __init__(self, error_message: Exception | str, error_detail: Optional[object] = None) -> None:
        if isinstance(error_message, Exception):
            formatted = _format_error_message(error_message, error_detail)
        else:
            formatted = str(error_message)
        super().__init__(formatted)
        self.error_message = formatted

    def __str__(self) -> str:
        return self.error_message
