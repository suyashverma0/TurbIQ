"""Leak-free per-engine feature engineering and RUL target generation component."""

from typing import List

import pandas as pd

from src.entity.artifact_entity import DataTransformationArtifact, FeatureEngineeringArtifact
from src.entity.config_entity import FeatureEngineeringConfig
from src.exception import PredictiveMaintenanceException
from src.logger import get_logger
from src.utils.main_utils import read_yaml
from src.utils.rul_utils import add_rul_target

logger = get_logger(__name__)


class FeatureEngineering:
    """Generates per-engine rolling statistics and explicit RUL targets without leakage."""

    def __init__(self, config: FeatureEngineeringConfig | None = None) -> None:
        self.config = config or FeatureEngineeringConfig()
        self.model_cfg = read_yaml(self.config.model_config_path)

    def _add_rolling_features(
        self, df: pd.DataFrame, sensor_cols: List[str], windows: List[int]
    ) -> pd.DataFrame:
        """Compute causal rolling mean and std strictly within each unit_number."""
        out = df.sort_values(["unit_number", "time_cycles"]).reset_index(drop=True).copy()
        grouped = out.groupby("unit_number", sort=False)

        new_cols = {}
        for w in windows:
            w_int = int(w)
            roll_mean = grouped[sensor_cols].transform(
                lambda s: s.rolling(window=w_int, min_periods=1).mean()
            )
            roll_std = grouped[sensor_cols].transform(
                lambda s: s.rolling(window=w_int, min_periods=1).std().fillna(0.0)
            )
            for col in sensor_cols:
                new_cols[f"{col}_roll_mean_{w_int}"] = roll_mean[col]
                new_cols[f"{col}_roll_std_{w_int}"] = roll_std[col]

        if new_cols:
            out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
        return out

    def build_features(
        self, transformation_artifact: DataTransformationArtifact
    ) -> FeatureEngineeringArtifact:
        """Generate rolling features and RUL targets for train/val, and rolling features for test."""
        try:
            train_df = pd.read_csv(transformation_artifact.train_path)
            val_df = pd.read_csv(transformation_artifact.val_path)
            test_df = pd.read_csv(transformation_artifact.test_path)

            base_features = list(transformation_artifact.feature_columns)
            sensor_cols = [c for c in base_features if c.startswith("sensor_")]
            windows = list(self.model_cfg["feature_engineering"].get("rolling_windows", [5, 10]))

            train_feat = self._add_rolling_features(train_df, sensor_cols, windows)
            val_feat = self._add_rolling_features(val_df, sensor_cols, windows)
            test_feat = self._add_rolling_features(test_df, sensor_cols, windows)

            rul_cfg = self.model_cfg["rul"]
            cap_rul = bool(rul_cfg.get("cap_rul", False))
            max_rul_cap = int(rul_cfg.get("max_rul_cap", 125))

            train_feat = add_rul_target(train_feat, cap_rul=cap_rul, max_rul_cap=max_rul_cap)
            val_feat = add_rul_target(val_feat, cap_rul=cap_rul, max_rul_cap=max_rul_cap)

            id_and_target = {"unit_number", "time_cycles", "RUL"}
            all_feature_cols = [c for c in train_feat.columns if c not in id_and_target]

            subset_dir = self.config.processed_dir / self.config.subset
            subset_dir.mkdir(parents=True, exist_ok=True)

            train_path = subset_dir / "train_features.csv"
            val_path = subset_dir / "val_features.csv"
            test_path = subset_dir / "test_features.csv"

            train_feat.to_csv(train_path, index=False)
            val_feat.to_csv(val_path, index=False)
            test_feat.to_csv(test_path, index=False)

            logger.info(
                "Engineered features for %s: total_features=%d, cap_rul=%s (max=%d)",
                self.config.subset,
                len(all_feature_cols),
                cap_rul,
                max_rul_cap,
            )
            return FeatureEngineeringArtifact(
                subset=self.config.subset,
                train_features_path=train_path,
                val_features_path=val_path,
                test_features_path=test_path,
                feature_columns=all_feature_cols,
                cap_rul_applied=cap_rul,
                max_rul_cap=max_rul_cap,
            )
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc
