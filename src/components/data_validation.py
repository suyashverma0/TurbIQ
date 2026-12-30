"""Data validation component for NASA C-MAPSS subsets."""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.entity.artifact_entity import DataValidationArtifact
from src.entity.config_entity import DataValidationConfig
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import read_yaml, write_json

logger = get_logger(__name__)


class DataValidation:
    """Validates C-MAPSS schema, numeric integrity, and train/test/RUL alignment."""

    def __init__(self, config: DataValidationConfig | None = None) -> None:
        self.config = config or DataValidationConfig()
        self.schema = read_yaml(self.config.schema_path)

    def _expected_columns(self) -> List[str]:
        cols = self.schema["columns"]
        return (
            list(cols["identifiers"])
            + list(cols["operational_settings"])
            + list(cols["sensors"])
        )

    def _validate_split_df(
        self, df: pd.DataFrame, split_name: str, expected_cols: List[str]
    ) -> List[str]:
        errors: List[str] = []
        if df.empty:
            errors.append(f"{split_name} DataFrame is empty.")
            return errors
        if list(df.columns) != expected_cols:
            errors.append(
                f"{split_name} columns do not match expected 26-column schema "
                f"(got {len(df.columns)} columns)."
            )
            return errors

        if df.isna().any().any():
            errors.append(f"{split_name} contains missing (NaN) values.")

        numeric_values = df.select_dtypes(include=[np.number]).to_numpy()
        if numeric_values.shape[1] != len(expected_cols):
            errors.append(f"{split_name} contains non-numeric columns.")
        elif not np.isfinite(numeric_values).all():
            errors.append(f"{split_name} contains infinite values.")

        if (df["unit_number"] <= 0).any() or (df["time_cycles"] <= 0).any():
            errors.append(f"{split_name} contains non-positive unit_number or time_cycles.")

        dup_count = int(df.duplicated(subset=["unit_number", "time_cycles"]).sum())
        if dup_count > 0:
            errors.append(f"{split_name} contains {dup_count} duplicate (unit_number, time_cycles) rows.")

        return errors

    def validate(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        rul_df: pd.DataFrame,
        raise_on_error: bool = True,
    ) -> DataValidationArtifact:
        """Run full validation and persist a JSON validation report."""
        try:
            expected_cols = self._expected_columns()
            errors: List[str] = []
            errors.extend(self._validate_split_df(train_df, "train", expected_cols))
            errors.extend(self._validate_split_df(test_df, "test", expected_cols))

            if rul_df.empty or "RUL" not in rul_df.columns:
                errors.append("RUL DataFrame is empty or missing 'RUL' column.")
            else:
                if rul_df["RUL"].isna().any() or (rul_df["RUL"] < 0).any():
                    errors.append("RUL DataFrame contains null or negative values.")
                if "unit_number" in test_df.columns:
                    test_units = int(test_df["unit_number"].nunique())
                    if len(rul_df) != test_units:
                        errors.append(
                            f"RUL row count ({len(rul_df)}) does not match test unit count ({test_units})."
                        )

            constant_cols: List[str] = []
            if not errors:
                feature_cols = [c for c in expected_cols if c not in ("unit_number", "time_cycles")]
                constant_cols = [c for c in feature_cols if train_df[c].nunique() <= 1]

            is_valid = len(errors) == 0
            report_path = self.config.report_dir / f"data_validation_{self.config.subset}.json"
            report_payload: Dict[str, object] = {
                "subset": self.config.subset,
                "is_valid": is_valid,
                "train_shape": list(train_df.shape),
                "test_shape": list(test_df.shape),
                "rul_shape": list(rul_df.shape),
                "constant_columns_train": constant_cols,
                "errors": errors,
            }
            write_json(report_path, report_payload)

            if not is_valid and raise_on_error:
                raise PredictiveMaintenanceException(
                    f"Data validation failed for {self.config.subset}: {'; '.join(errors)}"
                )

            logger.info(
                "Data validation for %s completed: is_valid=%s, constant_cols=%d",
                self.config.subset,
                is_valid,
                len(constant_cols),
            )
            return DataValidationArtifact(
                subset=self.config.subset,
                is_valid=is_valid,
                report_path=report_path,
                constant_columns=constant_cols,
                errors=errors,
            )
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc
