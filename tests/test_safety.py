from pathlib import Path

import numpy as np
import pytest

from hwil.controller import ControlCommand, load_controller_config
from hwil.safety import SafetyLayer, SafetyReason

CONTROLLER_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "controller.yaml"


def _expert_like_waypoints(
    speed_mps: float = 24.0,
    lateral_target_m: float = 0.0,
    accel_mps2: float = 0.0,
    n: int = 10,
    dt: float = 0.2,
) -> np.ndarray:
    t = np.arange(1, n + 1, dtype=np.float64) * dt
    s = speed_mps * t + 0.5 * accel_mps2 * (t**2)
    tau = t / t[-1]
    # Minimum-jerk lateral profile y(tau) = D * (10 tau^3 - 15 tau^4 + 6 tau^5).
    y = lateral_target_m * (10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5)
    return np.column_stack([s, y])


def test_valid_expert_like_waypoints_are_accepted():
    cfg = load_controller_config(CONTROLLER_CONFIG_PATH)
    safety = SafetyLayer.from_config(cfg)

    # (initial speed, waypoints): the ego speed passed to check() matches the plan's start.
    trajectories = [
        (24.0, _expert_like_waypoints(speed_mps=24.0)),
        (40.0, _expert_like_waypoints(speed_mps=40.0).astype(np.float32)),
        (23.0, _expert_like_waypoints(speed_mps=23.0, lateral_target_m=4.0)),
        (23.0, _expert_like_waypoints(speed_mps=23.0, lateral_target_m=-4.0)),
        (25.0, _expert_like_waypoints(speed_mps=25.0, accel_mps2=-3.5)),
        (22.0, _expert_like_waypoints(speed_mps=22.0, accel_mps2=2.0)),
    ]
    for ego_speed, waypoints in trajectories:
        decision = safety.check(waypoints, obs_timestamp=1.0, now=1.05, ego_speed=ego_speed)
        assert decision.accepted is True
        assert decision.reason is SafetyReason.OK

    assert safety.total_checks == len(trajectories)
    assert safety.rejected_checks == 0
    assert safety.counts[SafetyReason.OK] == len(trajectories)


def test_safety_rejects_each_invalid_class_with_expected_reason_and_fallback():
    cfg = load_controller_config(CONTROLLER_CONFIG_PATH)
    safety = SafetyLayer.from_config(cfg)
    expected_fallback = ControlCommand(acceleration=-2.0, steering=0.0)

    valid = _expert_like_waypoints(speed_mps=24.0)

    nan_wp = valid.copy()
    nan_wp[4, 1] = np.nan

    inf_wp = valid.copy()
    inf_wp[2, 0] = np.inf

    wrong_shape_wp = valid[:5]

    speed_80_wp = _expert_like_waypoints(speed_mps=80.0)

    accel_20_wp = _expert_like_waypoints(speed_mps=20.0, accel_mps2=20.0)
    late_accel_wp = _expert_like_waypoints(speed_mps=20.0)
    late_accel_wp[3:, 0] += np.arange(1, 8) * (20.0 * 0.2**2)

    lat_jump_wp = valid.copy()
    lat_jump_wp[3:, 1] += 5.0  # 5 m lateral jump in a single 0.2 s step

    backwards_wp = valid.copy()
    backwards_wp[:, 0] = -np.arange(1, 11, dtype=np.float64) * 2.0

    cases: list[tuple[np.ndarray, float, float, float, SafetyReason]] = [
        (nan_wp, 1.0, 1.02, 24.0, SafetyReason.NAN_OR_INF),
        (inf_wp, 1.0, 1.02, 24.0, SafetyReason.NAN_OR_INF),
        (valid, 1.0, 1.02, float("nan"), SafetyReason.NAN_OR_INF),
        (wrong_shape_wp, 1.0, 1.02, 24.0, SafetyReason.BAD_SHAPE),
        (np.zeros((10, 3)), 1.0, 1.02, 24.0, SafetyReason.BAD_SHAPE),
        (valid + 1j, 1.0, 1.02, 24.0, SafetyReason.BAD_SHAPE),
        (speed_80_wp, 1.0, 1.02, 24.0, SafetyReason.INFEASIBLE_SPEED),
        (_expert_like_waypoints(42.0), 1.0, 1.02, 42.0, SafetyReason.INFEASIBLE_SPEED),
        (accel_20_wp, 1.0, 1.02, 20.0, SafetyReason.INFEASIBLE_ACCEL),
        (late_accel_wp, 1.0, 1.02, 20.0, SafetyReason.INFEASIBLE_ACCEL),
        # A constant 35 m/s plan is smooth on its own, but not from a 10 m/s ego.
        (_expert_like_waypoints(35.0), 1.0, 1.02, 10.0, SafetyReason.INFEASIBLE_ACCEL),
        (lat_jump_wp, 1.0, 1.02, 24.0, SafetyReason.INFEASIBLE_LATERAL_JUMP),
        (backwards_wp, 1.0, 1.02, 24.0, SafetyReason.BACKWARDS),
        (valid, 1.0, 2.0, 24.0, SafetyReason.STALE_OBSERVATION),  # 1.0 s observation age
        (valid, 1.0, 0.99, 24.0, SafetyReason.STALE_OBSERVATION),
    ]

    for waypoints, obs_ts, now_ts, speed, expected_reason in cases:
        decision = safety.check(waypoints, obs_timestamp=obs_ts, now=now_ts, ego_speed=speed)
        assert decision.accepted is False
        assert decision.reason is expected_reason
        assert decision.fallback == expected_fallback
        assert decision.fallback_command == expected_fallback
        accel, steering = decision.fallback
        assert accel == pytest.approx(-2.0)
        assert steering == pytest.approx(0.0)


def test_exact_age_limit_allows_floating_point_rounding():
    safety = SafetyLayer()
    waypoints = _expert_like_waypoints(24.0)
    assert safety.check(waypoints, 0.1, 0.4, 24.0).accepted
    assert safety.check(waypoints, 0.1, 0.401, 24.0).reason is SafetyReason.STALE_OBSERVATION


@pytest.mark.parametrize("speed, braking", [(0.0, 0.0), (0.1, -0.5), (1.0, -2.0)])
def test_fallback_brakes_only_as_much_as_ego_can_slow_in_one_step(speed, braking):
    safety = SafetyLayer()
    decision = safety.check(np.empty((0, 2)), 0.0, 0.0, speed)
    assert decision.reason is SafetyReason.BAD_SHAPE
    assert decision.fallback == ControlCommand(braking, 0.0)


def test_safety_counters_accumulate_by_reason_and_reset():
    safety = SafetyLayer.from_config(load_controller_config(CONTROLLER_CONFIG_PATH))
    valid = _expert_like_waypoints(speed_mps=24.0)

    safety.check(valid, obs_timestamp=0.0, now=0.05, ego_speed=24.0)
    safety.check(valid, obs_timestamp=0.2, now=0.25, ego_speed=24.0)

    nan_wp = valid.copy()
    nan_wp[0, 0] = np.nan
    safety.check(nan_wp, obs_timestamp=0.4, now=0.45, ego_speed=24.0)
    safety.check(valid[:3], obs_timestamp=0.6, now=0.65, ego_speed=24.0)
    safety.check(
        _expert_like_waypoints(speed_mps=80.0), obs_timestamp=0.8, now=0.85, ego_speed=24.0
    )
    safety.check(
        _expert_like_waypoints(speed_mps=20.0, accel_mps2=20.0),
        obs_timestamp=1.0,
        now=1.05,
        ego_speed=20.0,
    )
    jump_wp = valid.copy()
    jump_wp[0:, 1] = 5.0
    safety.check(jump_wp, obs_timestamp=1.2, now=1.25, ego_speed=24.0)
    back_wp = valid.copy()
    back_wp[2, 0] = back_wp[1, 0] - 1.0
    safety.check(back_wp, obs_timestamp=1.4, now=1.45, ego_speed=24.0)
    safety.check(valid, obs_timestamp=1.6, now=2.6, ego_speed=24.0)

    summary = safety.counts_by_reason()
    assert summary == {
        "OK": 2,
        "NAN_OR_INF": 1,
        "BAD_SHAPE": 1,
        "INFEASIBLE_SPEED": 1,
        "INFEASIBLE_ACCEL": 1,
        "INFEASIBLE_LATERAL_JUMP": 1,
        "BACKWARDS": 1,
        "STALE_OBSERVATION": 1,
    }
    assert sum(summary.values()) == safety.total_checks == 9
    assert safety.rejected_checks == 7

    safety.reset_counts()
    assert safety.total_checks == 0
    assert safety.rejected_checks == 0
    assert all(count == 0 for count in safety.counts_by_reason().values())
