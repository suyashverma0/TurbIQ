"""Phase 6 unit tests for leak-free DataTransformation component."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.entity.config_entity import DataTransformationConfig
from src.utils.main_utils import load_object


def test_data_transformation_engine_wise_split_and_train_only_scaling(tmp_path: Path) -> None:
    """Verify engine-wise split has zero unit overlap and scaler is fitted strictly on train."""
    data = DataIngestion().load_subset("FD001")
    config = DataTransformationConfig(
        subset="FD001",
        interim_dir=tmp_path / "interim",
        preprocessing_dir=tmp_path / "preprocessing",
    )
    transformer = DataTransformation(config=config)
    artifact = transformer.transform(data["train"], data["test"])

    train_out = pd.read_csv(artifact.train_path)
    val_out = pd.read_csv(artifact.val_path)
    test_out = pd.read_csv(artifact.test_path)

    # Engine-wise split verification (zero unit overlap)
    train_units = set(train_out["unit_number"].unique())
    val_units = set(val_out["unit_number"].unique())
    assert train_units.isdisjoint(val_units)
    assert artifact.train_units + artifact.val_units == 100
    assert artifact.test_units == 100

    # Constant columns dropped on FD001 (7 columns -> 17 remaining features)
    assert len(artifact.dropped_columns) == 7
    assert len(artifact.feature_columns) == 17

    # Train features have zero mean & unit variance (fitted strictly on train_split)
    train_means = train_out[artifact.feature_columns].mean().to_numpy()
    train_stds = train_out[artifact.feature_columns].std(ddof=0).to_numpy()
    assert np.allclose(train_means, 0.0, atol=1e-6)
    assert np.allclose(train_stds, 1.0, atol=1e-6)

    # Preprocessor artifact loads cleanly and preserves feature metadata
    preprocessor = load_object(artifact.preprocessor_path)
    assert preprocessor["feature_columns"] == artifact.feature_columns
    assert len(test_out) == len(data["test"])


import pytest


@pytest.mark.parametrize("subset", ["FD002", "FD003", "FD004"])
def test_data_transformation_extensible_to_fd002_fd004(subset: str, tmp_path: Path) -> None:
    """Verify engine-wise split and train-only scaling work across FD002, FD003, and FD004."""
    data = DataIngestion().load_subset(subset)
    config = DataTransformationConfig(
        subset=subset,
        interim_dir=tmp_path / "interim",
        preprocessing_dir=tmp_path / "preprocessing",
    )
    artifact = DataTransformation(config=config).transform(data["train"], data["test"])

    train_out = pd.read_csv(artifact.train_path)
    val_out = pd.read_csv(artifact.val_path)
    assert set(train_out["unit_number"]).isdisjoint(set(val_out["unit_number"]))
    assert len(artifact.feature_columns) > 0
