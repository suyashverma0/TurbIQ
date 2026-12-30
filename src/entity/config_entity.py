"""Typed configuration entities for pipeline stages."""

from dataclasses import dataclass
from pathlib import Path

from src.constants import (
    INTERIM_DATA_DIR,
    MODEL_CONFIG_PATH,
    PREPROCESSING_DIR,
    REPORTS_DIR,
    SCHEMA_CONFIG_PATH,
)


@dataclass(frozen=True)
class DataValidationConfig:
    """Configuration for dataset schema and integrity validation."""

    subset: str = "FD001"
    schema_path: Path = SCHEMA_CONFIG_PATH
    report_dir: Path = REPORTS_DIR


@dataclass(frozen=True)
class DataTransformationConfig:
    """Configuration for leak-free engine-wise splitting and scaling."""

    subset: str = "FD001"
    model_config_path: Path = MODEL_CONFIG_PATH
    schema_path: Path = SCHEMA_CONFIG_PATH
    interim_dir: Path = INTERIM_DATA_DIR
    preprocessing_dir: Path = PREPROCESSING_DIR

from src.constants import PROCESSED_DATA_DIR


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Configuration for per-engine rolling feature engineering and RUL generation."""

    subset: str = "FD001"
    model_config_path: Path = MODEL_CONFIG_PATH
    processed_dir: Path = PROCESSED_DATA_DIR

from src.constants import MODELS_DIR


@dataclass(frozen=True)
class ModelTrainerConfig:
    """Configuration for traditional ML model training."""

    subset: str = "FD001"
    model_config_path: Path = MODEL_CONFIG_PATH
    models_dir: Path = MODELS_DIR
    reports_dir: Path = REPORTS_DIR

from typing import Optional


@dataclass(frozen=True)
class ModelEvaluationConfig:
    """Configuration for official test-set evaluation and MLflow tracking."""

    subset: str = "FD001"
    reports_dir: Path = REPORTS_DIR
    tracking_uri: Optional[str] = None
    experiment_name: Optional[str] = None
    log_to_mlflow: bool = True


@dataclass(frozen=True)
class ModelPusherConfig:
    """Configuration for promoting the best evaluated model to local storage."""

    subset: str = "FD001"
    models_dir: Path = MODELS_DIR
    model_config_path: Path = MODEL_CONFIG_PATH
