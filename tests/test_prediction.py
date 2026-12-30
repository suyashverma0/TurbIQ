"""Phase 11 unit and integration tests for LocalModelStorage, TrainingPipeline, and PredictionPipeline."""

from pathlib import Path

import pytest

from src.components.data_ingestion import DataIngestion
from src.exception import PredictiveMaintenanceException
from src.local_storage.model_storage import LocalModelStorage
from src.pipeline.prediction_pipeline import PredictionPipeline
from src.pipeline.training_pipeline import TrainingPipeline


def test_local_storage_missing_model_raises(tmp_path: Path) -> None:
    storage = LocalModelStorage(models_dir=tmp_path / "models")
    assert storage.is_model_available("FD001") is False
    with pytest.raises(PredictiveMaintenanceException, match="No production model found"):
        storage.load_production_bundle("FD001")


def test_training_and_prediction_pipeline_end_to_end_fd001(tmp_path: Path) -> None:
    """Verify full TrainingPipeline -> LocalModelStorage -> PredictionPipeline on FD001."""
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve().as_posix()}"
    pipeline = TrainingPipeline(
        subset="FD001",
        interim_dir=tmp_path / "interim",
        processed_dir=tmp_path / "processed",
        preprocessing_dir=tmp_path / "preprocessing",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        tracking_uri=tracking_uri,
        experiment_name="test-pipeline-fd001",
        log_to_mlflow=True,
    )
    result = pipeline.run(
        traditional_overrides={
            "random_forest": {"n_estimators": 10, "max_depth": 6, "n_jobs": 1},
            "xgboost": {"n_estimators": 15, "max_depth": 4, "n_jobs": 1},
        },
        lstm_overrides={"epochs": 1, "hidden_size": 16, "num_layers": 1, "batch_size": 128},
    )

    assert result.pusher_artifact.manifest_path.is_file()

    predictor = PredictionPipeline(subset="FD001", models_dir=tmp_path / "models")
    test_df = DataIngestion().load_subset("FD001")["test"]

    preds_df = predictor.predict_dataframe(test_df)
    assert len(preds_df) == 100
    assert (preds_df["predicted_rul"] >= 0.0).all()

    # Single-record prediction with MongoDB-style aliases
    sample_row = test_df.iloc[0].to_dict()
    sample_row["cycle"] = sample_row.pop("time_cycles")
    sample_row["operating_setting_1"] = sample_row.pop("op_setting_1")
    sample_row["operating_setting_2"] = sample_row.pop("op_setting_2")
    sample_row["operating_setting_3"] = sample_row.pop("op_setting_3")

    single_pred = predictor.predict_single(sample_row)
    assert single_pred["subset"] == "FD001"
    assert single_pred["predicted_rul"] >= 0.0

    # Missing required sensor raises PredictiveMaintenanceException
    sample_row.pop("sensor_2")
    with pytest.raises(PredictiveMaintenanceException, match="Missing required"):
        predictor.predict_single(sample_row)

from fastapi.testclient import TestClient

import app as fastapi_app


def test_fastapi_dashboard_health_predict_and_error_handling(monkeypatch, tmp_path: Path) -> None:
    """Verify FastAPI endpoints handle valid predictions, missing models (503), and history."""
    client = TestClient(fastapi_app.app)

    # Mock MongoDB as unconfigured for isolated unit test
    monkeypatch.setattr(fastapi_app, "_try_log_prediction_to_db", lambda record: False)

    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "simulated" in res_root.text.lower()

    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    # Valid FD001 prediction using the promoted production model
    sample_payload = {
        "subset": "FD001",
        "unit_number": 1,
        "time_cycles": 31,
        "op_setting_1": -0.0006,
        "op_setting_2": 0.0004,
        "op_setting_3": 100.0,
        "sensor_1": 518.67, "sensor_2": 642.58, "sensor_3": 1581.22, "sensor_4": 1398.91,
        "sensor_5": 14.62, "sensor_6": 21.61, "sensor_7": 554.42, "sensor_8": 2388.08,
        "sensor_9": 9056.40, "sensor_10": 1.30, "sensor_11": 47.23, "sensor_12": 521.79,
        "sensor_13": 2388.06, "sensor_14": 8130.11, "sensor_15": 8.4024, "sensor_16": 0.03,
        "sensor_17": 393.0, "sensor_18": 2388.0, "sensor_19": 100.0, "sensor_20": 38.81,
        "sensor_21": 23.3552,
    }
    res_pred = client.post("/api/predict", json=sample_payload)
    assert res_pred.status_code == 200
    body = res_pred.json()
    assert body["subset"] == "FD001"
    assert body["predicted_rul"] >= 0.0

    # Unavailable subset returns 503 gracefully
    bad_subset = dict(sample_payload, subset="FD002")
    res_503 = client.post("/api/predict", json=bad_subset)
    assert res_503.status_code == 503

    # Invalid input (negative unit_number) returns 422
    bad_input = dict(sample_payload, unit_number=-1)
    res_422 = client.post("/api/predict", json=bad_input)
    assert res_422.status_code == 422


def test_fastapi_history_with_mocked_mongodb(monkeypatch) -> None:
    """Verify /api/history returns unconfigured state cleanly and reads mocked MongoDB history."""
    client = TestClient(fastapi_app.app)

    class _UnconfiguredClient:
        is_configured = False

    monkeypatch.setattr(fastapi_app, "MongoDBClient", lambda: _UnconfiguredClient())
    res_unconf = client.get("/api/history")
    assert res_unconf.status_code == 200
    assert res_unconf.json() == {"mongodb_configured": False, "history": []}

    class _ConfiguredClient:
        is_configured = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    class _MockRepo:
        def __init__(self, client=None):
            pass

        def fetch_prediction_history(self, limit: int = 20):
            return [
                {
                    "subset": "FD001",
                    "unit_number": 1,
                    "last_cycle": 31,
                    "predicted_rul": 95.5,
                    "model_name": "lstm",
                }
            ]

    monkeypatch.setattr(fastapi_app, "MongoDBClient", lambda: _ConfiguredClient())
    monkeypatch.setattr(fastapi_app, "EngineDataRepository", _MockRepo)
    res_conf = client.get("/api/history?limit=5")
    assert res_conf.status_code == 200
    body = res_conf.json()
    assert body["mongodb_configured"] is True
    assert len(body["history"]) == 1
    assert body["history"][0]["subset"] == "FD001"
