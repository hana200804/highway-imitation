from pathlib import Path

import numpy as np
import pytest
import torch

from hwil.models import build_model
from hwil.models_pixels import PixelHistoryEncoder
from hwil.pixels import build_pixel_history, load_pixel_config
from hwil.train import load_training_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_pixel_config_resolves_stack_and_exact_observation_settings():
    config = load_pixel_config(CONFIGS / "pixels.yaml")
    assert config["env"]["id"] == "highway-v0"
    env_settings = config["env"]["config"]
    assert env_settings["simulation_frequency"] == 15
    assert env_settings["policy_frequency"] == 5
    assert env_settings["duration"] == 30
    assert config["sequence"]["history_frames"] == 5
    assert env_settings["observation"] == {
        "type": "GrayscaleObservation",
        "observation_shape": (160, 64),
        "stack_size": 5,
        "weights": [0.2989, 0.5870, 0.1140],
        "scaling": 1.5,
        "centering_position": [0.3, 0.5],
    }


@torch.inference_mode()
def test_pixel_encoder_is_deterministic_and_fits_the_existing_waypoint_head():
    config = load_pixel_config(CONFIGS / "pixels.yaml")
    observation = config["env"]["config"]["observation"]
    baseline = load_training_config(CONFIGS / "model_transformer.yaml")
    d_model = baseline["model"]["d_model"]
    k = config["sequence"]["history_frames"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        head = build_model(baseline).waypoint_head
        torch.manual_seed(42)
        first = PixelHistoryEncoder(history_frames=k, d_model=d_model)
        torch.manual_seed(42)
        second = PixelHistoryEncoder(history_frames=k, d_model=d_model)
        frames = torch.randint(0, 256, (2, k, *observation["observation_shape"]), dtype=torch.uint8)
    embedding = first(frames)
    assert embedding.shape == (2, 64)
    assert embedding.isfinite().all()
    torch.testing.assert_close(embedding, second(frames), rtol=0, atol=0)
    assert head(embedding).unflatten(-1, (-1, 2)).shape == (2, 10, 2)
    with pytest.raises(ValueError, match="shape"):
        first(frames[:, :-1])


def test_pixel_history_excludes_future_frames_and_rejects_incomplete_windows():
    frames = np.broadcast_to(np.arange(12, dtype=np.uint8)[:, None, None], (12, 8, 4)).copy()
    poisoned = frames.copy()
    poisoned[8:] = 255
    history = build_pixel_history(poisoned, t=7, history_frames=5)
    np.testing.assert_array_equal(history, build_pixel_history(frames, t=7, history_frames=5))
    np.testing.assert_array_equal(history[:, 0, 0], [3, 4, 5, 6, 7])
    for invalid_t in (-1, 3, len(frames)):
        with pytest.raises(ValueError, match="full history"):
            build_pixel_history(frames, t=invalid_t, history_frames=5)
