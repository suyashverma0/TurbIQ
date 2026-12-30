"""Traditional ML model training component (Linear Regression, Random Forest, XGBoost)."""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

from src.entity.artifact_entity import (
    FeatureEngineeringArtifact,
    LSTMTrainerArtifact,
    ModelMetrics,
    ModelTrainerArtifact,
)
from src.entity.config_entity import ModelTrainerConfig
from src.entity.estimator import RULLSTMRegressor, build_sequences_for_training
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import read_yaml, save_object, write_json
from src.utils.rul_utils import compute_nasa_score

logger = get_logger(__name__)

_MODEL_REGISTRY: Dict[str, Callable[..., Any]] = {
    "linear_regression": LinearRegression,
    "random_forest": RandomForestRegressor,
    "xgboost": XGBRegressor,
}


def evaluate_regression_predictions(
    y_true: np.ndarray, y_pred: np.ndarray
) -> ModelMetrics:
    """Compute MAE, RMSE, R2, and NASA PHM08 score."""
    return ModelMetrics(
        mae=round(float(mean_absolute_error(y_true, y_pred)), 4),
        rmse=round(float(root_mean_squared_error(y_true, y_pred)), 4),
        r2=round(float(r2_score(y_true, y_pred)), 4),
        nasa_score=round(float(compute_nasa_score(y_true, y_pred)), 4),
    )


class ModelTrainer:
    """Trains and compares traditional ML regressors on engine-wise split features."""

    def __init__(self, config: Optional[ModelTrainerConfig] = None) -> None:
        self.config = config or ModelTrainerConfig()
        self.model_cfg = read_yaml(self.config.model_config_path)

    def train_traditional_models(
        self,
        feature_artifact: FeatureEngineeringArtifact,
        param_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> ModelTrainerArtifact:
        """Train enabled traditional ML models on train_features and evaluate on val_features."""
        try:
            train_df = pd.read_csv(feature_artifact.train_features_path)
            val_df = pd.read_csv(feature_artifact.val_features_path)

            feature_cols = list(feature_artifact.feature_columns)
            X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
            y_train = train_df["RUL"].to_numpy(dtype=np.float32)
            X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
            y_val = val_df["RUL"].to_numpy(dtype=np.float32)

            models_cfg = self.model_cfg["models"]
            subset_models_dir = self.config.models_dir / self.config.subset
            subset_models_dir.mkdir(parents=True, exist_ok=True)

            trained_models: Dict[str, Path] = {}
            validation_metrics: Dict[str, ModelMetrics] = {}

            for model_name, constructor in _MODEL_REGISTRY.items():
                cfg = models_cfg.get(model_name, {})
                if not cfg.get("enabled", True):
                    continue

                params = dict(cfg.get("params") or {})
                if param_overrides and model_name in param_overrides:
                    params.update(param_overrides[model_name])

                estimator = constructor(**params)
                estimator.fit(X_train, y_train)

                y_val_pred = np.clip(estimator.predict(X_val), a_min=0.0, a_max=None)
                metrics = evaluate_regression_predictions(y_val, y_val_pred)

                model_path = subset_models_dir / f"{model_name}.pkl"
                save_object(model_path, estimator)

                trained_models[model_name] = model_path
                validation_metrics[model_name] = metrics
                logger.info(
                    "Trained %s (%s) -> val MAE=%.4f, RMSE=%.4f, R2=%.4f, NASA=%.4f",
                    model_name,
                    self.config.subset,
                    metrics.mae,
                    metrics.rmse,
                    metrics.r2,
                    metrics.nasa_score,
                )

            if not validation_metrics:
                raise PredictiveMaintenanceException("No traditional ML models were enabled for training.")

            best_model_name = min(
                validation_metrics.keys(),
                key=lambda name: validation_metrics[name].rmse,
            )
            best_model_path = trained_models[best_model_name]

            report_path = self.config.reports_dir / f"traditional_ml_{self.config.subset}.json"
            write_json(
                report_path,
                {
                    "subset": self.config.subset,
                    "best_model": best_model_name,
                    "validation_metrics": {k: asdict(v) for k, v in validation_metrics.items()},
                },
            )

            return ModelTrainerArtifact(
                subset=self.config.subset,
                trained_models=trained_models,
                validation_metrics=validation_metrics,
                best_model_name=best_model_name,
                best_model_path=best_model_path,
                feature_columns=feature_cols,
                report_path=report_path,
            )
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc

    def train_lstm_model(
        self,
        feature_artifact: FeatureEngineeringArtifact,
        param_overrides: Optional[Dict[str, Any]] = None,
    ) -> LSTMTrainerArtifact:
        """Train a PyTorch LSTM regressor on per-engine sequences and evaluate on validation."""
        try:
            lstm_cfg = self.model_cfg["models"]["lstm"]
            sequence_length = int(lstm_cfg.get("sequence_length", 30))
            params = dict(lstm_cfg.get("params") or {})
            if param_overrides:
                if "sequence_length" in param_overrides:
                    sequence_length = int(param_overrides["sequence_length"])
                params.update(param_overrides)

            hidden_size = int(params.get("hidden_size", 64))
            num_layers = int(params.get("num_layers", 2))
            dropout = float(params.get("dropout", 0.2))
            batch_size = int(params.get("batch_size", 64))
            epochs = int(params.get("epochs", 30))
            learning_rate = float(params.get("learning_rate", 0.001))
            random_state = int(params.get("random_state", 42))

            torch.manual_seed(random_state)
            np.random.seed(random_state)

            train_df = pd.read_csv(feature_artifact.train_features_path)
            val_df = pd.read_csv(feature_artifact.val_features_path)
            feature_cols = list(feature_artifact.feature_columns)

            X_train_seq, y_train_seq = build_sequences_for_training(
                train_df, feature_cols, sequence_length=sequence_length
            )
            X_val_seq, y_val_seq = build_sequences_for_training(
                val_df, feature_cols, sequence_length=sequence_length
            )

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = RULLSTMRegressor(
                input_size=len(feature_cols),
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            ).to(device)

            train_loader = DataLoader(
                TensorDataset(torch.from_numpy(X_train_seq), torch.from_numpy(y_train_seq)),
                batch_size=batch_size,
                shuffle=True,
            )
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

            model.train()
            for epoch in range(epochs):
                epoch_loss = 0.0
                for batch_x, batch_y in train_loader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    optimizer.zero_grad()
                    preds = model(batch_x)
                    loss = criterion(preds, batch_y)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += float(loss.item()) * len(batch_x)
                logger.info(
                    "LSTM (%s) epoch %d/%d - train_mse=%.4f",
                    self.config.subset,
                    epoch + 1,
                    epochs,
                    epoch_loss / max(len(X_train_seq), 1),
                )

            model.eval()
            with torch.no_grad():
                val_tensor = torch.from_numpy(X_val_seq).to(device)
                val_preds = model(val_tensor).cpu().numpy()

            val_preds = np.clip(val_preds, a_min=0.0, a_max=None)
            metrics = evaluate_regression_predictions(y_val_seq, val_preds)

            subset_models_dir = self.config.models_dir / self.config.subset
            subset_models_dir.mkdir(parents=True, exist_ok=True)
            model_path = subset_models_dir / "lstm_model.pt"

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "input_size": len(feature_cols),
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
                    "dropout": dropout,
                    "sequence_length": sequence_length,
                    "feature_columns": feature_cols,
                },
                model_path,
            )

            report_path = self.config.reports_dir / f"lstm_{self.config.subset}.json"
            write_json(
                report_path,
                {
                    "subset": self.config.subset,
                    "sequence_length": sequence_length,
                    "epochs": epochs,
                    "validation_metrics": asdict(metrics),
                },
            )

            logger.info(
                "Trained LSTM (%s) -> val MAE=%.4f, RMSE=%.4f, R2=%.4f, NASA=%.4f",
                self.config.subset,
                metrics.mae,
                metrics.rmse,
                metrics.r2,
                metrics.nasa_score,
            )
            return LSTMTrainerArtifact(
                subset=self.config.subset,
                model_path=model_path,
                validation_metrics=metrics,
                sequence_length=sequence_length,
                feature_columns=feature_cols,
                report_path=report_path,
            )
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc
