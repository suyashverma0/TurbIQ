"""PyTorch LSTM architecture and leak-free per-engine sequence builders."""

from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn


class RULLSTMRegressor(nn.Module):
    """Multi-layer LSTM regressor predicting Remaining Useful Life from cycle sequences."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


def _pad_sequence_left(values: np.ndarray, sequence_length: int) -> np.ndarray:
    """Left-pad a short trajectory with its earliest cycle so shape is (sequence_length, F)."""
    if len(values) >= sequence_length:
        return values[-sequence_length:]
    pad_count = sequence_length - len(values)
    pad_rows = np.repeat(values[:1], repeats=pad_count, axis=0)
    return np.vstack([pad_rows, values])


def build_sequences_for_training(
    df: pd.DataFrame,
    feature_cols: List[str],
    sequence_length: int,
    target_col: str = "RUL",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build sliding-window (N, seq_len, F) sequences strictly within each engine unit."""
    ordered = df.sort_values(["unit_number", "time_cycles"]).reset_index(drop=True)
    sequences: List[np.ndarray] = []
    targets: List[float] = []

    for _, unit_df in ordered.groupby("unit_number", sort=False):
        feat_vals = unit_df[feature_cols].to_numpy(dtype=np.float32)
        rul_vals = unit_df[target_col].to_numpy(dtype=np.float32)

        if len(unit_df) < sequence_length:
            sequences.append(_pad_sequence_left(feat_vals, sequence_length))
            targets.append(float(rul_vals[-1]))
            continue

        for end_idx in range(sequence_length, len(unit_df) + 1):
            start_idx = end_idx - sequence_length
            sequences.append(feat_vals[start_idx:end_idx])
            targets.append(float(rul_vals[end_idx - 1]))

    return np.stack(sequences).astype(np.float32), np.asarray(targets, dtype=np.float32)


def build_last_sequences_per_unit(
    df: pd.DataFrame,
    feature_cols: List[str],
    sequence_length: int,
) -> Tuple[np.ndarray, List[int]]:
    """Build one (seq_len, F) sequence from the latest cycles of each sorted engine unit."""
    ordered = df.sort_values(["unit_number", "time_cycles"]).reset_index(drop=True)
    sequences: List[np.ndarray] = []
    unit_ids: List[int] = []

    for unit_id, unit_df in ordered.groupby("unit_number", sort=True):
        feat_vals = unit_df[feature_cols].to_numpy(dtype=np.float32)
        sequences.append(_pad_sequence_left(feat_vals, sequence_length))
        unit_ids.append(int(unit_id))

    return np.stack(sequences).astype(np.float32), unit_ids
