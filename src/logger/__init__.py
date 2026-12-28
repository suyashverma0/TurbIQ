"""Structured logging setup for the application."""

import logging
from datetime import datetime
from pathlib import Path

from src.constants import LOGS_DIR


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger writing to both console and a timestamped log file."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(name)s:%(lineno)d - %(message)s"
    )

    log_file: Path = LOGS_DIR / f"{datetime.now().strftime('%Y_%m_%d')}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger
