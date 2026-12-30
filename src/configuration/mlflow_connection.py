"""MLflow experiment tracking configuration."""

import os
from pathlib import Path
from typing import Optional

import mlflow

from src.constants import ROOT_DIR
from src.logger import get_logger

logger = get_logger(__name__)

DEFAULT_EXPERIMENT_NAME = "nasa-cmapss-rul"


def configure_mlflow(
    tracking_uri: Optional[str] = None,
    experiment_name: Optional[str] = None,
) -> str:
    """Configure MLflow tracking URI and active experiment via the MLflow API."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        uri = f"sqlite:///{(ROOT_DIR / 'mlflow.db').resolve().as_posix()}"
    elif uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        if uri.startswith("file:./") or uri.startswith("file:.\\"):
            rel = uri.split("file:", 1)[1]
            uri = (ROOT_DIR / rel).resolve().as_uri()

    exp_name = experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp_name)
    logger.info("Configured MLflow experiment '%s'.", exp_name)
    return exp_name
