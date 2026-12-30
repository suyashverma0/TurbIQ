"""FastAPI application for NASA C-MAPSS Turbofan Engine RUL Prediction."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.configuration.mongo_db_connection import MongoDBClient
from src.constants import MODELS_DIR, ROOT_DIR
from src.data_access.engine_data import EngineDataRepository
from src.exception import PredictiveMaintenanceException
from src.local_storage.model_storage import LocalModelStorage
from src.logger import get_logger
from src.pipeline.prediction_pipeline import PredictionPipeline

logger = get_logger(__name__)

app = FastAPI(
    title="NASA Turbofan Engine Predictive Maintenance",
    description="Remaining Useful Life (RUL) prediction API for the simulated NASA C-MAPSS dataset.",
    version="0.1.0",
)

TEMPLATES_DIR = ROOT_DIR / "templates"
STATIC_DIR = ROOT_DIR / "static"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class SensorPredictionRequest(BaseModel):
    """Validated single-cycle engine sensor input matching NASA C-MAPSS 26-column schema."""

    subset: Literal["FD001", "FD002", "FD003", "FD004"] = "FD001"
    unit_number: int = Field(default=1, ge=1)
    time_cycles: int = Field(default=1, ge=1)
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float


def get_models_dir() -> Path:
    """Return active models directory (overridable in tests)."""
    return MODELS_DIR


def _try_log_prediction_to_db(record: Dict[str, Any]) -> bool:
    """Persist prediction history to MongoDB Atlas if configured; fail gracefully otherwise."""
    client = MongoDBClient()
    if not client.is_configured:
        return False
    try:
        with client:
            repo = EngineDataRepository(client=client)
            repo.save_prediction_history(record)
        return True
    except Exception as exc:
        logger.warning("Could not persist prediction history to MongoDB: %s", type(exc).__name__)
        return False


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    """Render the HTML/CSS/JS predictive maintenance dashboard."""
    storage = LocalModelStorage(models_dir=get_models_dir())
    available_subsets = [s for s in ("FD001", "FD002", "FD003", "FD004") if storage.is_model_available(s)]
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "available_subsets": available_subsets,
            "dataset_notice": "NASA C-MAPSS is a simulated turbofan engine degradation dataset.",
        },
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service health, available local models, and database configuration status."""
    storage = LocalModelStorage(models_dir=get_models_dir())
    available = [s for s in ("FD001", "FD002", "FD003", "FD004") if storage.is_model_available(s)]
    db_configured = MongoDBClient().is_configured
    return {
        "status": "ok",
        "available_models": available,
        "mongodb_configured": db_configured,
    }


@app.post("/api/predict")
def predict_rul(payload: SensorPredictionRequest) -> Dict[str, Any]:
    """Validate sensor input and predict Remaining Useful Life (cycles)."""
    models_dir = get_models_dir()
    storage = LocalModelStorage(models_dir=models_dir)
    if not storage.is_model_available(payload.subset):
        raise HTTPException(
            status_code=503,
            detail=f"No trained production model available for subset '{payload.subset}'.",
        )

    try:
        pipeline = PredictionPipeline(subset=payload.subset, models_dir=models_dir)
        record = payload.model_dump()
        subset = record.pop("subset")
        result = pipeline.predict_single(record)
        response = {
            "subset": subset,
            "unit_number": int(result["unit_number"]),
            "last_cycle": int(result["last_cycle"]),
            "predicted_rul": float(result["predicted_rul"]),
            "model_name": str(result["model_name"]),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        response["saved_to_history"] = _try_log_prediction_to_db(response)
        return response
    except PredictiveMaintenanceException as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Unexpected prediction error: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Internal prediction error.") from exc


@app.get("/api/history")
def prediction_history(limit: int = 20) -> Dict[str, Any]:
    """Return recent prediction history from MongoDB Atlas when configured."""
    client = MongoDBClient()
    if not client.is_configured:
        return {"mongodb_configured": False, "history": []}
    try:
        with client:
            repo = EngineDataRepository(client=client)
            items: List[Dict[str, Any]] = repo.fetch_prediction_history(limit=min(max(limit, 1), 100))
        return {"mongodb_configured": True, "history": items}
    except Exception as exc:
        logger.warning("Failed to fetch prediction history: %s", type(exc).__name__)
        return {"mongodb_configured": True, "history": [], "warning": "History unavailable"}
