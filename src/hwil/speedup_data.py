"""Identify supplemental expert windows in the SPEED_UP evaluation speed range."""

from collections.abc import Sequence

import numpy as np

from hwil.dataset import EGO_SPEED_INDEX, verified_window_indices
from hwil.language import Instruction, LabelThresholds, LabelWindow, label_instruction


def speed_band(speeds: np.ndarray, anchor_mps: Sequence[float]) -> np.ndarray:
    lower, upper = anchor_mps
    if not (np.isfinite(lower) and np.isfinite(upper) and 0 < lower <= upper):
        raise ValueError("Expected an ordered, positive speed band")
    return (speeds >= lower) & (speeds <= upper)


def speedup_anchors(
    episode: dict[str, np.ndarray],
    history_frames: int,
    prediction_steps: int,
    anchor_mps: Sequence[float],
    thresholds: LabelThresholds,
) -> np.ndarray:
    """Use the existing oracle and require an in-band anchor with causal history."""
    speeds = episode["ego"][:, EGO_SPEED_INDEX]
    lanes = episode["ego_lane_index"]
    anchors, _, _ = verified_window_indices(len(speeds), history_frames, prediction_steps)
    eligible = []
    for anchor in anchors[speed_band(speeds[anchors], anchor_mps)]:
        span = slice(anchor, anchor + prediction_steps + 1)
        window = LabelWindow(lanes[span], speeds[span])
        if label_instruction(window, thresholds) == Instruction.SPEED_UP:
            eligible.append(anchor)
    return np.asarray(eligible, dtype=np.int64)
