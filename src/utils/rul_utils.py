"""Remaining Useful Life (RUL) target generation and NASA scoring utilities."""

from typing import Union

import numpy as np
import pandas as pd


def add_rul_target(
    df: pd.DataFrame,
    cap_rul: bool = False,
    max_rul_cap: int = 125,
    target_col: str = "RUL",
) -> pd.DataFrame:
    """Compute per-engine RUL = max(time_cycles) - time_cycles with explicit optional capping."""
    out = df.copy()
    max_cycles = out.groupby("unit_number")["time_cycles"].transform("max")
    rul = (max_cycles - out["time_cycles"]).astype("int64")
    if cap_rul:
        rul = rul.clip(upper=int(max_rul_cap))
    out[target_col] = rul
    return out


def compute_nasa_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
) -> float:
    """Compute the asymmetric NASA PHM08 C-MAPSS RUL scoring function (lower is better)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    diff = y_p - y_t
    # Clip exponent argument to prevent float64 overflow on extreme errors
    scores = np.where(
        diff < 0,
        np.exp(np.clip(-diff / 13.0, a_min=None, a_max=50.0)) - 1.0,
        np.exp(np.clip(diff / 10.0, a_min=None, a_max=50.0)) - 1.0,
    )
    return float(np.sum(scores))
