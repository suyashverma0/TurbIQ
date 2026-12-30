"""Typed artifact entities returned by pipeline components."""

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class DataValidationArtifact:
    """Outputs produced by DataValidation."""

    subset: str
    is_valid: bool
    report_path: Path
    constant_columns: List[str]
    errors: List[str]


@dataclass(frozen=True)
class DataTransformationArtifact:
    """Outputs produced by DataTransformation."""

    subset: str
    train_path: Path
    val_path: Path
    test_path: Path
    preprocessor_path: Path
    feature_columns: List[str]
    dropped_columns: List[str]
    train_units: int
    val_units: int
    test_units: int


@dataclass(frozen=True)
class FeatureEngineeringArtifact:
    """Outputs produced by FeatureEngineering."""

    subset: str
    train_features_path: Path
    val_features_path: Path
    test_features_path: Path
    feature_columns: List[str]
    cap_rul_applied: bool
    max_rul_cap: int

from typing import Dict


@dataclass(frozen=True)
class ModelMetrics:
    """Regression and PHM08 evaluation metrics."""

    mae: float
    rmse: float
    r2: float
    nasa_score: float


@dataclass(frozen=True)
class ModelTrainerArtifact:
    """Outputs produced by traditional ML ModelTrainer."""

    subset: str
    trained_models: Dict[str, Path]
    validation_metrics: Dict[str, ModelMetrics]
    best_model_name: str
    best_model_path: Path
    feature_columns: List[str]
    report_path: Path


@dataclass(frozen=True)
class LSTMTrainerArtifact:
    """Outputs produced by PyTorch LSTM training."""

    subset: str
    model_path: Path
    validation_metrics: ModelMetrics
    sequence_length: int
    feature_columns: List[str]
    report_path: Path


@dataclass(frozen=True)
class ModelEvaluationArtifact:
    """Outputs produced by ModelEvaluation across traditional ML and LSTM models."""

    subset: str
    test_metrics: Dict[str, ModelMetrics]
    best_model_name: str
    best_model_type: str
    best_model_path: Path
    report_path: Path


@dataclass(frozen=True)
class ModelPusherArtifact:
    """Outputs produced by ModelPusher."""

    subset: str
    manifest_path: Path
    production_dir: Path
    promoted_model_name: str
