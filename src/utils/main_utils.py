"""Shared utility functions for configuration loading and file I/O."""

from pathlib import Path
from typing import Any, Dict

import yaml

from src.exception import PredictiveMaintenanceException


def read_yaml(file_path: Path) -> Dict[str, Any]:
    """Load and return a YAML file as a dictionary."""
    try:
        if not file_path.is_file():
            raise FileNotFoundError(f"YAML configuration file not found: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            content = yaml.safe_load(f)
        if not isinstance(content, dict):
            raise ValueError(f"Expected mapping in YAML file: {file_path}")
        return content
    except Exception as exc:
        raise PredictiveMaintenanceException(exc) from exc
