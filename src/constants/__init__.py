"""Project-wide constants for paths and configuration keys."""

from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent

CONFIG_DIR: Path = ROOT_DIR / "config"
MODEL_CONFIG_PATH: Path = CONFIG_DIR / "model.yaml"
SCHEMA_CONFIG_PATH: Path = CONFIG_DIR / "schema.yaml"
DATABASE_CONFIG_PATH: Path = CONFIG_DIR / "database.yaml"

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw" / "CMAPSSData"
INTERIM_DATA_DIR: Path = DATA_DIR / "interim"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

ARTIFACTS_DIR: Path = ROOT_DIR / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
PREPROCESSING_DIR: Path = ARTIFACTS_DIR / "preprocessing"
REPORTS_DIR: Path = ARTIFACTS_DIR / "reports"
PREDICTIONS_DIR: Path = ARTIFACTS_DIR / "predictions"

LOGS_DIR: Path = ROOT_DIR / "logs"

MONGO_URI_ENV_KEY: str = "MONGO_URI"
MONGO_DATABASE_ENV_KEY: str = "MONGO_DATABASE"
MONGODB_URI_ENV_KEY: str = "MONGODB_URI"
MONGODB_DATABASE_ENV_KEY: str = "MONGODB_DATABASE"
DEFAULT_DATABASE_NAME: str = "nasa_predictive_maintenance"
