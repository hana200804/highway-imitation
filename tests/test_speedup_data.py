import numpy as np
import pytest

from hwil.data import expert_speeds
from hwil.language import LabelThresholds
from hwil.speedup_data import fixed_class_weights, speed_band, speedup_anchors


def test_expert_speed_draw_is_reproducible_and_below_target():
    config = {"initial_mps": [24.0, 25.0], "target_mps": 30.0}
    speed, target = expert_speeds(config, 2026)
    assert 24.0 <= speed <= 25.0 < target == 30.0
    assert expert_speeds(config, 2026) == (speed, target)
    with pytest.raises(ValueError, match="below the IDM target"):
        expert_speeds({**config, "target_mps": 25.0}, 2026)


def test_speedup_anchors_require_speed_gain_without_lane_change():
    ego = np.zeros((9, 6))
    ego[:, 3] = [24, 25, 26, 27, 25, 26, 27, 28, 29]
    episode = {"ego": ego, "ego_lane_index": np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])}
    actual = speedup_anchors(episode, 2, 2, [24, 26], LabelThresholds())
    assert actual.tolist() == [1, 5]
    assert speed_band(np.array([23.9, 24, 26, 26.1]), [24, 26]).tolist() == [
        False,
        True,
        True,
        False,
    ]
    with pytest.raises(ValueError, match="speed band"):
        speed_band(ego[:, 3], [26, 24])


def test_augmentation_preserves_sampling_mass_per_class():
    original = np.array([0, 0, 0, 0, 3])
    augmented = np.append(original, [3, 3])
    weights = fixed_class_weights(original, augmented, 0.5)
    assert weights[:4].sum() == 2
    assert weights[4:].sum() == pytest.approx(1)
    assert weights[4] == weights[5] == weights[6]
    assert np.array_equal(fixed_class_weights(original, original, 0.5), [0.5] * 4 + [1])
