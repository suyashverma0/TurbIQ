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

import json
import pickle


def write_json(file_path: Path, data: Dict[str, Any]) -> Path:
    """Write a dictionary to a formatted JSON file."""
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return file_path
    except Exception as exc:
        raise PredictiveMaintenanceException(exc) from exc


def save_object(file_path: Path, obj: Any) -> Path:
    """Serialize a Python object to disk using pickle."""
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(obj, f)
        return file_path
    except Exception as exc:
        raise PredictiveMaintenanceException(exc) from exc


def load_object(file_path: Path) -> Any:
    """Load a serialized Python object from disk."""
    try:
        if not file_path.is_file():
            raise FileNotFoundError(f"Serialized object not found: {file_path}")
        with open(file_path, "rb") as f:
            return pickle.load(f)
    except Exception as exc:
        raise PredictiveMaintenanceException(exc) from exc
