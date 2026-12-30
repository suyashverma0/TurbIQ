"""Phase 7 unit tests for RUL generation, NASA score, and FeatureEngineering."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.feature_engineering import FeatureEngineering
from src.entity.config_entity import DataTransformationConfig, FeatureEngineeringConfig
from src.utils.rul_utils import add_rul_target, compute_nasa_score


def test_add_rul_target_uncapped_and_capped() -> None:
    df = pd.DataFrame(
        {
            "unit_number": [1, 1, 1, 2, 2],
            "time_cycles": [1, 2, 3, 1, 200],
        }
    )
    uncapped = add_rul_target(df, cap_rul=False)
    assert uncapped["RUL"].tolist() == [2, 1, 0, 199, 0]

    capped = add_rul_target(df, cap_rul=True, max_rul_cap=125)
    assert capped["RUL"].tolist() == [2, 1, 0, 125, 0]


def test_nasa_score_asymmetry() -> None:
    assert compute_nasa_score([10, 20], [10, 20]) == 0.0
    early_score = compute_nasa_score([50], [40])  # d = -10 -> exp(10/13) - 1
    late_score = compute_nasa_score([50], [60])   # d = +10 -> exp(10/10) - 1
    assert late_score > early_score


def test_feature_engineering_fd001_leak_free(tmp_path: Path) -> None:
    data = DataIngestion().load_subset("FD001")
    trans_cfg = DataTransformationConfig(
        subset="FD001",
        interim_dir=tmp_path / "interim",
        preprocessing_dir=tmp_path / "preprocessing",
    )
    trans_art = DataTransformation(config=trans_cfg).transform(data["train"], data["test"])

    feat_cfg = FeatureEngineeringConfig(
        subset="FD001",
        processed_dir=tmp_path / "processed",
    )
    fe = FeatureEngineering(config=feat_cfg)
    feat_art = fe.build_features(trans_art)

    train_feat = pd.read_csv(feat_art.train_features_path)
    val_feat = pd.read_csv(feat_art.val_features_path)
    test_feat = pd.read_csv(feat_art.test_features_path)

    sensor_cols = [c for c in trans_art.feature_columns if c.startswith("sensor_")]
    expected_feature_count = len(trans_art.feature_columns) + len(sensor_cols) * 2 * 2
    assert len(feat_art.feature_columns) == expected_feature_count

    assert "RUL" in train_feat.columns
    assert "RUL" in val_feat.columns
    assert "RUL" not in test_feat.columns

    assert not train_feat[feat_art.feature_columns].isna().any().any()
    assert not val_feat[feat_art.feature_columns].isna().any().any()
    assert not test_feat[feat_art.feature_columns].isna().any().any()

    # Cross-engine isolation check
    df_a = pd.DataFrame(
        {
            "unit_number": [1, 1, 2, 2],
            "time_cycles": [1, 2, 1, 2],
            "sensor_2": [10.0, 20.0, 1000.0, 2000.0],
        }
    )
    df_b = df_a.copy()
    df_b.loc[df_b["unit_number"] == 2, "sensor_2"] = -9999.0
    res_a = fe._add_rolling_features(df_a, ["sensor_2"], [5])
    res_b = fe._add_rolling_features(df_b, ["sensor_2"], [5])
    assert np.allclose(
        res_a[res_a["unit_number"] == 1]["sensor_2_roll_mean_5"],
        res_b[res_b["unit_number"] == 1]["sensor_2_roll_mean_5"],
    )
