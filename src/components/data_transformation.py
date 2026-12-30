"""Leak-free data transformation component (engine-wise split and train-only scaling)."""

from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.entity.artifact_entity import DataTransformationArtifact
from src.entity.config_entity import DataTransformationConfig
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import read_yaml, save_object

logger = get_logger(__name__)


class DataTransformation:
    """Performs engine-wise train/validation splitting and train-fitted feature scaling."""

    def __init__(self, config: DataTransformationConfig | None = None) -> None:
        self.config = config or DataTransformationConfig()
        self.model_cfg = read_yaml(self.config.model_config_path)
        self.schema = read_yaml(self.config.schema_path)

    def _split_engine_wise(self, train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split training data strictly by unit_number so no engine appears in both splits."""
        split_cfg = self.model_cfg["data_split"]
        val_size = float(split_cfg["validation_size"])
        random_state = int(split_cfg["random_state"])

        splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
        train_idx, val_idx = next(splitter.split(train_df, groups=train_df["unit_number"]))

        train_split = train_df.iloc[train_idx].reset_index(drop=True)
        val_split = train_df.iloc[val_idx].reset_index(drop=True)

        train_units = set(train_split["unit_number"].unique())
        val_units = set(val_split["unit_number"].unique())
        if not train_units.isdisjoint(val_units):
            raise PredictiveMaintenanceException("Data leakage detected: overlapping engine units across splits.")

        return train_split, val_split

    def transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> DataTransformationArtifact:
        """Split train data engine-wise, drop train-constant columns, scale on train only, and save."""
        try:
            train_split, val_split = self._split_engine_wise(train_df)

            id_cols = list(self.schema["columns"]["identifiers"])
            candidate_features: List[str] = [c for c in train_split.columns if c not in id_cols]

            drop_const = bool(self.model_cfg["feature_engineering"].get("drop_constant_columns", True))
            dropped_cols: List[str] = []
            if drop_const:
                dropped_cols = [c for c in candidate_features if train_split[c].nunique() <= 1]

            feature_cols = [c for c in candidate_features if c not in dropped_cols]
            if not feature_cols:
                raise PredictiveMaintenanceException("No non-constant feature columns remain after filtering.")

            scaler = StandardScaler()
            scaler.fit(train_split[feature_cols])

            train_out = train_split[id_cols].copy()
            val_out = val_split[id_cols].copy()
            test_out = test_df[id_cols].copy()

            train_out[feature_cols] = scaler.transform(train_split[feature_cols])
            val_out[feature_cols] = scaler.transform(val_split[feature_cols])
            test_out[feature_cols] = scaler.transform(test_df[feature_cols])

            subset_dir = self.config.interim_dir / self.config.subset
            subset_dir.mkdir(parents=True, exist_ok=True)

            train_path = subset_dir / "train_transformed.csv"
            val_path = subset_dir / "val_transformed.csv"
            test_path = subset_dir / "test_transformed.csv"

            train_out.to_csv(train_path, index=False)
            val_out.to_csv(val_path, index=False)
            test_out.to_csv(test_path, index=False)

            preprocessor_path = self.config.preprocessing_dir / f"{self.config.subset}_preprocessor.pkl"
            save_object(
                preprocessor_path,
                {
                    "scaler": scaler,
                    "feature_columns": feature_cols,
                    "dropped_columns": dropped_cols,
                    "id_columns": id_cols,
                },
            )

            logger.info(
                "Transformed %s: train_units=%d, val_units=%d, test_units=%d, features=%d, dropped=%d",
                self.config.subset,
                train_out["unit_number"].nunique(),
                val_out["unit_number"].nunique(),
                test_out["unit_number"].nunique(),
                len(feature_cols),
                len(dropped_cols),
            )
            return DataTransformationArtifact(
                subset=self.config.subset,
                train_path=train_path,
                val_path=val_path,
                test_path=test_path,
                preprocessor_path=preprocessor_path,
                feature_columns=feature_cols,
                dropped_columns=dropped_cols,
                train_units=int(train_out["unit_number"].nunique()),
                val_units=int(val_out["unit_number"].nunique()),
                test_units=int(test_out["unit_number"].nunique()),
            )
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc
