"""Official test-set model evaluation and MLflow experiment tracking component."""

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import mlflow
import numpy as np
import pandas as pd
import torch

from src.components.model_trainer import evaluate_regression_predictions
from src.configuration.mlflow_connection import configure_mlflow
from src.entity.artifact_entity import (
    FeatureEngineeringArtifact,
    LSTMTrainerArtifact,
    ModelEvaluationArtifact,
    ModelMetrics,
    ModelTrainerArtifact,
)
from src.entity.config_entity import ModelEvaluationConfig
from src.entity.estimator import RULLSTMRegressor, build_last_sequences_per_unit
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import load_object, write_json

logger = get_logger(__name__)


class ModelEvaluation:
    """Evaluates traditional ML and PyTorch LSTM models on official test RUL labels."""

    def __init__(self, config: Optional[ModelEvaluationConfig] = None) -> None:
        self.config = config or ModelEvaluationConfig()

    @staticmethod
    def _extract_last_cycle_features(
        test_df: pd.DataFrame, feature_cols: list[str]
    ) -> np.ndarray:
        """Select the final observed cycle per sorted unit_number to align with RUL_FD00X."""
        last_rows = (
            test_df.sort_values(["unit_number", "time_cycles"])
            .groupby("unit_number", as_index=False, sort=True)
            .last()
        )
        return last_rows[feature_cols].to_numpy(dtype=np.float32)

    def _log_model_run_to_mlflow(
        self,
        model_name: str,
        model_type: str,
        val_metrics: ModelMetrics,
        test_metrics: ModelMetrics,
        artifact_path: Path,
        extra_params: Dict[str, object],
    ) -> None:
        with mlflow.start_run(run_name=f"{self.config.subset}_{model_name}"):
            mlflow.log_params(
                {
                    "subset": self.config.subset,
                    "model_name": model_name,
                    "model_type": model_type,
                    **extra_params,
                }
            )
            mlflow.log_metrics(
                {
                    "val_mae": val_metrics.mae,
                    "val_rmse": val_metrics.rmse,
                    "val_r2": val_metrics.r2,
                    "val_nasa_score": val_metrics.nasa_score,
                    "test_mae": test_metrics.mae,
                    "test_rmse": test_metrics.rmse,
                    "test_r2": test_metrics.r2,
                    "test_nasa_score": test_metrics.nasa_score,
                }
            )
            if artifact_path.is_file():
                mlflow.log_artifact(str(artifact_path))

    def evaluate(
        self,
        feature_artifact: FeatureEngineeringArtifact,
        rul_df: pd.DataFrame,
        traditional_artifact: Optional[ModelTrainerArtifact] = None,
        lstm_artifact: Optional[LSTMTrainerArtifact] = None,
    ) -> ModelEvaluationArtifact:
        """Evaluate all trained models on official test data and log runs to MLflow."""
        try:
            if traditional_artifact is None and lstm_artifact is None:
                raise PredictiveMaintenanceException("At least one trained model artifact is required.")

            test_df = pd.read_csv(feature_artifact.test_features_path)
            y_test_true = rul_df["RUL"].to_numpy(dtype=np.float32)

            if self.config.log_to_mlflow:
                configure_mlflow(
                    tracking_uri=self.config.tracking_uri,
                    experiment_name=self.config.experiment_name,
                )

            test_metrics: Dict[str, ModelMetrics] = {}
            model_paths: Dict[str, Path] = {}
            model_types: Dict[str, str] = {}

            if traditional_artifact is not None:
                X_test_last = self._extract_last_cycle_features(
                    test_df, traditional_artifact.feature_columns
                )
                for model_name, model_path in traditional_artifact.trained_models.items():
                    estimator = load_object(model_path)
                    y_pred = np.clip(estimator.predict(X_test_last), a_min=0.0, a_max=None)
                    metrics = evaluate_regression_predictions(y_test_true, y_pred)
                    test_metrics[model_name] = metrics
                    model_paths[model_name] = model_path
                    model_types[model_name] = "traditional"

                    if self.config.log_to_mlflow:
                        self._log_model_run_to_mlflow(
                            model_name=model_name,
                            model_type="traditional",
                            val_metrics=traditional_artifact.validation_metrics[model_name],
                            test_metrics=metrics,
                            artifact_path=model_path,
                            extra_params={
                                "num_features": len(traditional_artifact.feature_columns),
                                "cap_rul": feature_artifact.cap_rul_applied,
                            },
                        )

            if lstm_artifact is not None:
                ckpt = torch.load(lstm_artifact.model_path, map_location="cpu", weights_only=False)
                lstm_model = RULLSTMRegressor(
                    input_size=ckpt["input_size"],
                    hidden_size=ckpt["hidden_size"],
                    num_layers=ckpt["num_layers"],
                    dropout=ckpt["dropout"],
                )
                lstm_model.load_state_dict(ckpt["state_dict"])
                lstm_model.eval()

                X_test_seq, _ = build_last_sequences_per_unit(
                    test_df,
                    ckpt["feature_columns"],
                    sequence_length=ckpt["sequence_length"],
                )
                with torch.no_grad():
                    y_pred_lstm = np.clip(
                        lstm_model(torch.from_numpy(X_test_seq)).numpy(),
                        a_min=0.0,
                        a_max=None,
                    )
                lstm_metrics = evaluate_regression_predictions(y_test_true, y_pred_lstm)
                test_metrics["lstm"] = lstm_metrics
                model_paths["lstm"] = lstm_artifact.model_path
                model_types["lstm"] = "lstm"

                if self.config.log_to_mlflow:
                    self._log_model_run_to_mlflow(
                        model_name="lstm",
                        model_type="lstm",
                        val_metrics=lstm_artifact.validation_metrics,
                        test_metrics=lstm_metrics,
                        artifact_path=lstm_artifact.model_path,
                        extra_params={
                            "num_features": len(lstm_artifact.feature_columns),
                            "sequence_length": lstm_artifact.sequence_length,
                            "cap_rul": feature_artifact.cap_rul_applied,
                        },
                    )

            best_model_name = min(
                test_metrics.keys(),
                key=lambda name: test_metrics[name].rmse,
            )
            best_model_path = model_paths[best_model_name]
            best_model_type = model_types[best_model_name]

            report_path = self.config.reports_dir / f"model_evaluation_{self.config.subset}.json"
            write_json(
                report_path,
                {
                    "subset": self.config.subset,
                    "best_model": best_model_name,
                    "best_model_type": best_model_type,
                    "test_metrics": {k: asdict(v) for k, v in test_metrics.items()},
                },
            )

            logger.info(
                "Evaluated %d models on %s official test set -> best=%s (RMSE=%.4f)",
                len(test_metrics),
                self.config.subset,
                best_model_name,
                test_metrics[best_model_name].rmse,
            )
            return ModelEvaluationArtifact(
                subset=self.config.subset,
                test_metrics=test_metrics,
                best_model_name=best_model_name,
                best_model_type=best_model_type,
                best_model_path=best_model_path,
                report_path=report_path,
            )
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc
