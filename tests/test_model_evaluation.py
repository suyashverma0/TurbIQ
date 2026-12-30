"""Phase 10 unit tests for ModelEvaluation and MLflow experiment tracking."""

from pathlib import Path

import mlflow

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.feature_engineering import FeatureEngineering
from src.components.model_evaluation import ModelEvaluation
from src.components.model_trainer import ModelTrainer
from src.entity.config_entity import (
    DataTransformationConfig,
    FeatureEngineeringConfig,
    ModelEvaluationConfig,
    ModelTrainerConfig,
)


def test_model_evaluation_and_mlflow_tracking_fd001(tmp_path: Path) -> None:
    """Verify all 4 models evaluate on official FD001 test RUL and log real MLflow runs."""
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
    trad_art = trainer.train_traditional_models(
        feat_art,
        param_overrides={
            "random_forest": {"n_estimators": 10, "max_depth": 6, "n_jobs": 1},
            "xgboost": {"n_estimators": 15, "max_depth": 4, "n_jobs": 1},
        },
    )
    lstm_art = trainer.train_lstm_model(
        feat_art,
        param_overrides={"epochs": 1, "hidden_size": 16, "num_layers": 1, "batch_size": 128},
    )

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve().as_posix()}"
    evaluator = ModelEvaluation(
        ModelEvaluationConfig(
            subset="FD001",
            reports_dir=tmp_path / "reports",
            tracking_uri=tracking_uri,
            experiment_name="test-nasa-cmapss",
            log_to_mlflow=True,
        )
    )
    eval_art = evaluator.evaluate(
        feature_artifact=feat_art,
        rul_df=data["rul"],
        traditional_artifact=trad_art,
        lstm_artifact=lstm_art,
    )

    assert set(eval_art.test_metrics.keys()) == {
        "linear_regression",
        "random_forest",
        "xgboost",
        "lstm",
    }
    assert eval_art.report_path.is_file()
    assert eval_art.best_model_path.is_file()

    min_rmse_name = min(eval_art.test_metrics.keys(), key=lambda k: eval_art.test_metrics[k].rmse)
    assert eval_art.best_model_name == min_rmse_name

    # Verify real MLflow runs were created
    runs = mlflow.search_runs(experiment_names=["test-nasa-cmapss"])
    assert len(runs) == 4
    assert "metrics.test_rmse" in runs.columns
    assert "metrics.test_nasa_score" in runs.columns
