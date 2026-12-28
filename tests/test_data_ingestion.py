"""Phase 2 tests for NASA C-MAPSS raw dataset extraction and ingestion."""

import pytest

from src.components.data_ingestion import DataIngestion
from src.constants import RAW_DATA_DIR
from src.exception import PredictiveMaintenanceException


def test_expected_raw_files_present() -> None:
    """Verify all 14 files from CMAPSSData.zip exist in data/raw/CMAPSSData/."""
    expected_files = [
        "readme.txt",
        "Damage Propagation Modeling.pdf",
    ]
    for subset in ("FD001", "FD002", "FD003", "FD004"):
        expected_files.extend([f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt"])

    for filename in expected_files:
        assert (RAW_DATA_DIR / filename).is_file(), f"Missing raw file: {filename}"


@pytest.mark.parametrize("subset", ["FD001", "FD002", "FD003", "FD004"])
def test_subset_26_column_structure_and_integrity(subset: str) -> None:
    """Verify 26-column schema, no nulls, no duplicate unit-cycles, and RUL alignment."""
    ingestion = DataIngestion()
    data = ingestion.load_subset(subset)
    report = ingestion.inspect_subset(subset)

    assert report.train_cols == 26
    assert report.test_cols == 26
    assert report.train_nulls == 0
    assert report.test_nulls == 0
    assert report.rul_nulls == 0
    assert report.train_duplicate_unit_cycles == 0
    assert report.test_duplicate_unit_cycles == 0
    assert report.test_units == report.rul_count

    assert (data["train"]["unit_number"] > 0).all()
    assert (data["train"]["time_cycles"] > 0).all()
    assert (data["test"]["unit_number"] > 0).all()
    assert (data["test"]["time_cycles"] > 0).all()
    assert (data["rul"]["RUL"] >= 0).all()


def test_invalid_subset_raises_custom_exception() -> None:
    """Verify unsupported subset names raise PredictiveMaintenanceException."""
    ingestion = DataIngestion()
    with pytest.raises(PredictiveMaintenanceException):
        ingestion.load_subset("FD999")
