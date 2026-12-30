"""Inference pipeline loading local production bundles for RUL prediction."""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from src.components.feature_engineering import FeatureEngineering
from src.constants import MODELS_DIR
from src.entity.estimator import build_last_sequences_per_unit
from src.exception import PredictiveMaintenanceException
from src.local_storage.model_storage import LocalModelStorage

_COLUMN_ALIASES = {
    "cycle": "time_cycles",
    "operating_setting_1": "op_setting_1",
    "operating_setting_2": "op_setting_2",
    "operating_setting_3": "op_setting_3",
}


class PredictionPipeline:
    """Generates Remaining Useful Life predictions from a local production bundle."""

    def __init__(self, subset: str = "FD001", models_dir: Path = MODELS_DIR) -> None:
        self.subset = subset
        self.storage = LocalModelStorage(models_dir=models_dir)
        self._bundle = self.storage.load_production_bundle(subset)
        self.manifest: Dict[str, Any] = self._bundle["manifest"]
        self.preprocessor: Dict[str, Any] = self._bundle["preprocessor"]
        self.model: Any = self._bundle["model"]
        self._fe = FeatureEngineering()

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize aliases, validate active columns, scale, and build rolling features."""
        work = df.rename(columns=_COLUMN_ALIASES).copy()
        if "unit_number" not in work.columns:
            work["unit_number"] = 1
        if "time_cycles" not in work.columns:
            work["time_cycles"] = np.arange(1, len(work) + 1)

        base_features: List[str] = list(self.preprocessor["feature_columns"])
        missing = [c for c in base_features if c not in work.columns]
        if missing:
            raise PredictiveMaintenanceException(
                f"Missing required sensor/setting columns for prediction: {missing}"
            )

        scaler = self.preprocessor["scaler"]
        work[base_features] = scaler.transform(work[base_features])

        sensor_cols = [c for c in base_features if c.startswith("sensor_")]
        windows = [int(w) for w in self.manifest.get("rolling_windows", [5, 10])]
        return self._fe._add_rolling_features(work, sensor_cols, windows)

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict RUL for the latest observed cycle of each engine unit in df."""
        try:
            if df.empty:
                raise PredictiveMaintenanceException("Input DataFrame for prediction is empty.")

            feat_df = self._prepare_features(df)
            feature_cols: List[str] = list(self.manifest["feature_columns"])
            model_type = self.manifest["model_type"]

            if model_type == "lstm":
                seq_len = int(self.manifest.get("sequence_length") or 30)
                X_seq, unit_ids = build_last_sequences_per_unit(feat_df, feature_cols, seq_len)
                with torch.no_grad():
                    preds = self.model(torch.from_numpy(X_seq)).cpu().numpy()
                last_cycles = (
                    feat_df.sort_values(["unit_number", "time_cycles"])
                    .groupby("unit_number", sort=True)["time_cycles"]
                    .last()
                    .tolist()
                )
            else:
                last_rows = (
                    feat_df.sort_values(["unit_number", "time_cycles"])
                    .groupby("unit_number", as_index=False, sort=True)
                    .last()
                )
                unit_ids = [int(u) for u in last_rows["unit_number"].tolist()]
                last_cycles = [int(c) for c in last_rows["time_cycles"].tolist()]
                X_last = last_rows[feature_cols].to_numpy(dtype=np.float32)
                preds = self.model.predict(X_last)

            preds = np.clip(preds, a_min=0.0, a_max=None)
            return pd.DataFrame(
                {
                    "subset": self.subset,
                    "unit_number": unit_ids,
                    "last_cycle": last_cycles,
                    "predicted_rul": [round(float(p), 2) for p in preds],
                    "model_name": self.manifest["model_name"],
                }
            )
        except PredictiveMaintenanceException:
            raise
        except Exception as exc:
            raise PredictiveMaintenanceException(exc) from exc

    def predict_single(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Predict RUL from a single engine cycle snapshot dictionary."""
        df = pd.DataFrame([record])
        res = self.predict_dataframe(df)
        return res.iloc[0].to_dict()
