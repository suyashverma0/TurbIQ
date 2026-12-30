"""Phase 1 verification tests for project structure, configuration, and placeholders."""

from pathlib import Path

import yaml

from src.configuration.mongo_db_connection import MongoDBClient
from src.constants import (
    DATABASE_CONFIG_PATH,
    MODEL_CONFIG_PATH,
    ROOT_DIR,
    SCHEMA_CONFIG_PATH,
)
from src.data_access.engine_data import EngineDataRepository
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger


def test_required_directories_exist() -> None:
    """Verify core Phase 1 directories are present."""
    expected_dirs = [
        "config",
        "notebook",
        "data/raw/CMAPSSData",
        "data/interim",
        "data/processed",
        "artifacts/models",
        "artifacts/preprocessing",
        "artifacts/reports",
        "artifacts/predictions",
        "src/components",
        "src/configuration",
        "src/constants",
        "src/data_access",
        "src/entity",
        "src/exception",
        "src/logger",
        "src/local_storage",
        "src/pipeline",
        "src/utils",
        "templates",
        "static/css",
        "static/js",
        "tests",
        "logs",
        ".github/workflows",
    ]
    for rel_path in expected_dirs:
        assert (ROOT_DIR / rel_path).is_dir(), f"Missing directory: {rel_path}"


def test_required_root_files_exist() -> None:
    """Verify core Phase 1 root files are present."""
    expected_files = [
        "requirements.txt",
        "setup.py",
        "pyproject.toml",
        ".gitignore",
        ".env.example",
        "AGENTS.md",
        "README.md",
    ]
    for rel_path in expected_files:
        assert (ROOT_DIR / rel_path).is_file(), f"Missing file: {rel_path}"


def test_yaml_configs_are_valid() -> None:
    """Verify all YAML configuration files parse cleanly."""
    for config_path in (MODEL_CONFIG_PATH, SCHEMA_CONFIG_PATH, DATABASE_CONFIG_PATH):
        assert config_path.is_file(), f"Missing config: {config_path}"
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert isinstance(data, dict) and len(data) > 0


def test_schema_has_26_columns() -> None:
    """Verify C-MAPSS schema defines 2 identifiers + 3 settings + 21 sensors = 26 columns."""
    with open(SCHEMA_CONFIG_PATH, "r", encoding="utf-8") as f:
        schema = yaml.safe_load(f)
    cols = schema["columns"]
    total = len(cols["identifiers"]) + len(cols["operational_settings"]) + len(cols["sensors"])
    assert total == 26
    assert schema["dataset"]["expected_column_count"] == 26


def test_mongodb_placeholder_does_not_connect(monkeypatch) -> None:
    """Verify MongoDBClient placeholder initializes safely without credentials."""
    monkeypatch.delenv("MONGO_URI", raising=False)
    monkeypatch.delenv("MONGODB_URI", raising=False)
    client = MongoDBClient(load_env=False)
    assert client.is_configured is False
    assert client.database_name == "nasa_predictive_maintenance"
    repo = EngineDataRepository(client=client)
    assert repo.client is client


def test_logger_and_exception() -> None:
    """Verify logger and custom exception instantiate cleanly."""
    logger = get_logger("test_phase1")
    logger.info("Phase 1 setup check")
    exc = PredictiveMaintenanceException("sample error")
    assert "sample error" in str(exc)
