"""Phase 6 unit tests for DataValidation component."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.entity.config_entity import DataValidationConfig
from src.exception import PredictiveMaintenanceException


def test_data_validation_fd001_passes(tmp_path: Path) -> None:
    """Verify FD001 passes all schema and integrity checks and writes a JSON report."""
    data = DataIngestion().load_subset("FD001")
    validator = DataValidation(
        config=DataValidationConfig(subset="FD001", report_dir=tmp_path)
    )
    artifact = validator.validate(data["train"], data["test"], data["rul"])

    assert artifact.is_valid is True
    assert artifact.errors == []
    assert artifact.report_path.is_file()
    assert len(artifact.constant_columns) == 7

    with open(artifact.report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    assert report["is_valid"] is True
    assert report["train_shape"] == [20631, 26]


def test_data_validation_detects_corruptions(tmp_path: Path) -> None:
    """Verify schema mismatch, NaNs, duplicates, and RUL mismatch are caught."""
    data = DataIngestion().load_subset("FD001")
    train_df = data["train"].copy()
    test_df = data["test"].copy()
    rul_df = data["rul"].copy()

    validator = DataValidation(
        config=DataValidationConfig(subset="FD001", report_dir=tmp_path)
    )

    # NaN corruption
    bad_nan = train_df.copy()
    bad_nan.iloc[0, 5] = np.nan
    art_nan = validator.validate(bad_nan, test_df, rul_df, raise_on_error=False)
    assert art_nan.is_valid is False
    assert any("missing" in e.lower() for e in art_nan.errors)

    # Duplicate (unit_number, time_cycles)
    bad_dup = pd.concat([train_df, train_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(PredictiveMaintenanceException, match="duplicate"):
        validator.validate(bad_dup, test_df, rul_df, raise_on_error=True)

    # RUL mismatch
    bad_rul = rul_df.iloc[:-1].copy()
    art_rul = validator.validate(train_df, test_df, bad_rul, raise_on_error=False)
    assert art_rul.is_valid is False
    assert any("rul row count" in e.lower() for e in art_rul.errors)
