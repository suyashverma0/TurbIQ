"""Phase 8 unit tests for traditional ML ModelTrainer."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.feature_engineering import FeatureEngineering
from src.components.model_trainer import ModelTrainer
from src.entity.config_entity import (
    DataTransformationConfig,
    FeatureEngineeringConfig,
    ModelTrainerConfig,
)
from src.utils.main_utils import load_object


def test_traditional_ml_trainer_fd001(tmp_path: Path) -> None:
    """Verify Linear Regression, Random Forest, and XGBoost train, evaluate, and save cleanly."""
    data = DataIngestion().load_subset("FD001")
    trans_art = DataTransformation(
        DataTransformationConfig(
            subset="FD001",
            interim_dir=tmp_path / "interim",
            preprocessing_dir=tmp_path / "preprocessing",
        )
    ).transform(data["train"], data["test"])

    feat_art = FeatureEngineering(
        FeatureEngineeringConfig(
            subset="FD001",
            processed_dir=tmp_path / "processed",
        )
    ).build_features(trans_art)

    trainer = ModelTrainer(
        ModelTrainerConfig(
            subset="FD001",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
    )
    artifact = trainer.train_traditional_models(
        feat_art,
        param_overrides={
            "random_forest": {"n_estimators": 15, "max_depth": 8, "n_jobs": 1},
            "xgboost": {"n_estimators": 20, "max_depth": 4, "n_jobs": 1},
        },
    )

    assert set(artifact.trained_models.keys()) == {"linear_regression", "random_forest", "xgboost"}
    assert artifact.best_model_path.is_file()
    assert artifact.report_path.is_file()

    # Best model must match minimum RMSE
    min_rmse_name = min(
        artifact.validation_metrics.keys(),
        key=lambda k: artifact.validation_metrics[k].rmse,
    )
    assert artifact.best_model_name == min_rmse_name

    # Verify saved model loads and predicts finite non-negative RUL values
    best_model = load_object(artifact.best_model_path)
    val_df = pd.read_csv(feat_art.val_features_path)
    preds = np.clip(best_model.predict(val_df[artifact.feature_columns].to_numpy(dtype=np.float32)), 0.0, None)
    assert np.isfinite(preds).all()
    assert (preds >= 0.0).all()

import torch

from src.entity.estimator import (
    RULLSTMRegressor,
    build_last_sequences_per_unit,
    build_sequences_for_training,
)


def test_lstm_sequence_builders_respect_engine_boundaries() -> None:
    """Verify sliding windows never cross unit_number boundaries and short sequences left-pad."""
    df = pd.DataFrame(
        {
            "unit_number": [1, 1, 1, 1, 2, 2],
            "time_cycles": [1, 2, 3, 4, 1, 2],
            "f1": [10.0, 20.0, 30.0, 40.0, 100.0, 200.0],
            "RUL": [3, 2, 1, 0, 1, 0],
        }
    )
    X_seq, y_seq = build_sequences_for_training(df, ["f1"], sequence_length=3)
    # Unit 1 (4 rows, seq_len=3) -> 2 windows; Unit 2 (2 rows < 3) -> 1 left-padded window
    assert X_seq.shape == (3, 3, 1)
    assert y_seq.tolist() == [1.0, 0.0, 0.0]
    assert X_seq[0, :, 0].tolist() == [10.0, 20.0, 30.0]
    assert X_seq[2, :, 0].tolist() == [100.0, 100.0, 200.0]

    X_last, unit_ids = build_last_sequences_per_unit(df, ["f1"], sequence_length=3)
    assert unit_ids == [1, 2]
    assert X_last.shape == (2, 3, 1)
    assert X_last[0, :, 0].tolist() == [20.0, 30.0, 40.0]
    assert X_last[1, :, 0].tolist() == [100.0, 100.0, 200.0]


def test_lstm_trainer_fd001(tmp_path: Path) -> None:
    """Verify PyTorch LSTM trains on FD001 sequences, saves .pt checkpoint, and predicts."""
    data = DataIngestion().load_subset("FD001")
    trans_art = DataTransformation(
        DataTransformationConfig(
            subset="FD001",
            interim_dir=tmp_path / "interim",
            preprocessing_dir=tmp_path / "preprocessing",
        )
    ).transform(data["train"], data["test"])

    feat_art = FeatureEngineering(
        FeatureEngineeringConfig(
            subset="FD001",
            processed_dir=tmp_path / "processed",
        )
    ).build_features(trans_art)

    trainer = ModelTrainer(
        ModelTrainerConfig(
            subset="FD001",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
    )
    lstm_art = trainer.train_lstm_model(
        feat_art,
        param_overrides={"epochs": 2, "hidden_size": 16, "num_layers": 1, "batch_size": 128},
    )

    assert lstm_art.model_path.is_file()
    assert lstm_art.report_path.is_file()
    assert np.isfinite(lstm_art.validation_metrics.rmse)

    ckpt = torch.load(lstm_art.model_path, map_location="cpu", weights_only=False)
    reloaded = RULLSTMRegressor(
        input_size=ckpt["input_size"],
        hidden_size=ckpt["hidden_size"],
        num_layers=ckpt["num_layers"],
        dropout=ckpt["dropout"],
    )
    reloaded.load_state_dict(ckpt["state_dict"])
    reloaded.eval()

    test_df = pd.read_csv(feat_art.test_features_path)
    X_test_last, unit_ids = build_last_sequences_per_unit(
        test_df, ckpt["feature_columns"], sequence_length=ckpt["sequence_length"]
    )
    assert len(unit_ids) == 100
    with torch.no_grad():
        preds = np.clip(reloaded(torch.from_numpy(X_test_last)).numpy(), 0.0, None)
    assert preds.shape == (100,)
    assert np.isfinite(preds).all()
