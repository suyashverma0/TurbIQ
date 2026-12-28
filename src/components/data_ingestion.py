"""Raw NASA C-MAPSS data ingestion and verification component."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.constants import RAW_DATA_DIR, REPORTS_DIR, SCHEMA_CONFIG_PATH
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import read_yaml

logger = get_logger(__name__)


@dataclass(frozen=True)
class SubsetInspectionReport:
    """Actual derived inspection metrics for a single C-MAPSS subset."""

    subset: str
    train_rows: int
    train_cols: int
    train_units: int
    test_rows: int
    test_cols: int
    test_units: int
    rul_count: int
    train_nulls: int
    test_nulls: int
    rul_nulls: int
    train_duplicate_unit_cycles: int
    test_duplicate_unit_cycles: int
    constant_columns: List[str]


class DataIngestion:
    """Reads and verifies raw NASA C-MAPSS files without modifying source files."""

    def __init__(
        self,
        raw_data_dir: Path = RAW_DATA_DIR,
        schema_path: Path = SCHEMA_CONFIG_PATH,
    ) -> None:
        self.raw_data_dir = raw_data_dir
        self.schema = read_yaml(schema_path)
        self.column_names: List[str] = self._build_column_names()

    def _build_column_names(self) -> List[str]:
        cols = self.schema["columns"]
        ordered = (
            list(cols["identifiers"])
            + list(cols["operational_settings"])
            + list(cols["sensors"])
        )
        expected_count = int(self.schema["dataset"]["expected_column_count"])
        if len(ordered) != expected_count:
            raise PredictiveMaintenanceException(
                f"Schema column count mismatch: expected {expected_count}, got {len(ordered)}"
            )
        return ordered

    def _load_space_delimited_table(self, file_path: Path) -> pd.DataFrame:
        if not file_path.is_file():
            raise PredictiveMaintenanceException(f"Dataset file not found: {file_path}")
        df = pd.read_csv(file_path, sep=r"\s+", header=None)
        if df.shape[1] != len(self.column_names):
            raise PredictiveMaintenanceException(
                f"Column count mismatch in {file_path.name}: "
                f"expected {len(self.column_names)}, got {df.shape[1]}"
            )
        df.columns = self.column_names
        return df

    def load_subset(self, subset: str = "FD001") -> Dict[str, pd.DataFrame]:
        """Load train, test, and RUL DataFrames for a validated C-MAPSS subset."""
        try:
            allowed_subsets = set(self.schema["dataset"]["subsets"])
            if subset not in allowed_subsets:
                raise ValueError(f"Unsupported subset '{subset}'. Allowed: {sorted(allowed_subsets)}")

            train_df = self._load_space_delimited_table(self.raw_data_dir / f"train_{subset}.txt")
            test_df = self._load_space_delimited_table(self.raw_data_dir / f"test_{subset}.txt")

            rul_path = self.raw_data_dir / f"RUL_{subset}.txt"
            if not rul_path.is_file():
                raise FileNotFoundError(f"RUL file not found: {rul_path}")
            rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=[self.schema["target"]["name"]])

            logger.info(
                "Loaded subset %s: train=%s, test=%s, rul=%s",
                subset,
                train_df.shape,
                test_df.shape,
                rul_df.shape,
            )
            return {"train": train_df, "test": test_df, "rul": rul_df}
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc

    def inspect_subset(self, subset: str = "FD001") -> SubsetInspectionReport:
        """Compute actual dimensions, null counts, duplicates, and constant columns."""
        data = self.load_subset(subset)
        train_df = data["train"]
        test_df = data["test"]
        rul_df = data["rul"]

        feature_cols = [c for c in self.column_names if c not in ("unit_number", "time_cycles")]
        constant_cols = [col for col in feature_cols if train_df[col].nunique() <= 1]

        return SubsetInspectionReport(
            subset=subset,
            train_rows=int(train_df.shape[0]),
            train_cols=int(train_df.shape[1]),
            train_units=int(train_df["unit_number"].nunique()),
            test_rows=int(test_df.shape[0]),
            test_cols=int(test_df.shape[1]),
            test_units=int(test_df["unit_number"].nunique()),
            rul_count=int(rul_df.shape[0]),
            train_nulls=int(train_df.isna().sum().sum()),
            test_nulls=int(test_df.isna().sum().sum()),
            rul_nulls=int(rul_df.isna().sum().sum()),
            train_duplicate_unit_cycles=int(train_df.duplicated(subset=["unit_number", "time_cycles"]).sum()),
            test_duplicate_unit_cycles=int(test_df.duplicated(subset=["unit_number", "time_cycles"]).sum()),
            constant_columns=constant_cols,
        )

    def ingest_subset_to_mongodb(
        self,
        subset: str = "FD001",
        repository: object = None,
        enforce_storage_check: bool = True,
    ) -> object:
        """Load a validated C-MAPSS subset and ingest it idempotently into MongoDB."""
        from src.data_access.engine_data import EngineDataRepository

        repo = repository if isinstance(repository, EngineDataRepository) else EngineDataRepository()
        data = self.load_subset(subset)
        return repo.ingest_subset(
            subset=subset,
            train_df=data["train"],
            test_df=data["test"],
            rul_df=data["rul"],
            enforce_storage_check=enforce_storage_check,
        )


def export_inspection_report(output_path: Path = REPORTS_DIR / "dataset_inspection.json") -> Path:
    """Inspect all configured subsets and write the derived report to JSON."""
    ingestion = DataIngestion()
    subsets = ingestion.schema["dataset"]["subsets"]
    report = {subset: asdict(ingestion.inspect_subset(subset)) for subset in subsets}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Exported dataset inspection report to %s", output_path)
    return output_path


if __name__ == "__main__":
    export_inspection_report()
