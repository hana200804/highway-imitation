"""Configure pixel observations and build causal grayscale history windows."""

from pathlib import Path

import numpy as np

from hwil.config import Config, load_config

PIXEL_SPEED_POLICY = "pixels_speed"
PIXEL_POLICY_TYPES = frozenset({"pixels", PIXEL_SPEED_POLICY})


def load_pixel_config(path: str | Path) -> Config:
    """Resolve the base YAML and adapt the observation mapping for HighwayEnv."""
    path = Path(path)
    overrides = load_config(path)
    base = path.parent / overrides.pop("extends")
    config = load_config(base, overrides=overrides)
    observation = overrides["env"]["config"]["observation"]
    if observation["stack_size"] != config["sequence"]["history_frames"]:
        raise ValueError("Observation stack_size must match sequence.history_frames")
    # HighwayEnv concatenates this shape with a tuple and takes observation settings as a whole.
    config["env"]["config"]["observation"] = {
        **observation,
        "observation_shape": tuple(observation["observation_shape"]),
    }
    return config


def latest_pixel_frame(observation: np.ndarray) -> np.ndarray:
    """Copy the newest rendered frame and reject constant images from a failed renderer."""
    frame = observation[-1]
    if frame.size == 0 or np.ptp(frame) == 0:
        raise ValueError("Empty or constant grayscale frame. Check SDL_VIDEODRIVER and rendering.")
    return frame.copy()


def build_pixel_history(frames: np.ndarray, *, t: int, history_frames: int) -> np.ndarray:
    """Select oldest-to-newest uint8 frames through t from one episode in (T, W, H) order."""
    if frames.ndim != 3 or frames.dtype != np.uint8:
        raise ValueError("Expected uint8 frames with shape (T, W, H)")
    if history_frames < 1:
        raise ValueError("history_frames must be positive")
    if not history_frames - 1 <= t < len(frames):
        raise ValueError("Anchor t must have a full history within the episode")
    return frames[t - history_frames + 1 : t + 1]
