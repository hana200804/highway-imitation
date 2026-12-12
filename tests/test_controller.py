import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from highway_env.vehicle.kinematics import Vehicle

from hwil.controller import (
    ControlCommand,
    ControllerConfig,
    PurePursuitController,
    load_controller_config,
    to_env_action,
)

CONTROLLER_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "controller.yaml"


def _straight_waypoints(speed_mps: float, n: int = 10, dt: float = 0.2) -> np.ndarray:
    steps = np.arange(1, n + 1, dtype=np.float64)
    waypoints = np.zeros((n, 2), dtype=np.float64)
    waypoints[:, 0] = speed_mps * steps * dt
    return waypoints


def test_controller_config_loads_only_the_immediate_parent(tmp_path):
    (tmp_path / "parent.yaml").write_text(
        "extends: missing.yaml\nsafety: {max_obs_age_s: 0.3}\n", encoding="utf-8"
    )
    child = tmp_path / "child.yaml"
    child.write_text("extends: parent.yaml\nsafety: {max_obs_age_s: 0.2}\n", encoding="utf-8")

    assert load_controller_config(child) == {
        "extends": "missing.yaml",
        "safety": {"max_obs_age_s": 0.2},
    }


def test_controller_limits_and_rate_limits_on_random_and_extreme_waypoints():
    cfg = load_controller_config(CONTROLLER_CONFIG_PATH)
    controller = PurePursuitController.from_config(cfg)
    c_cfg = controller.config
    accel_min, accel_max = c_cfg.acceleration_limits_mps2
    steer_min, steer_max = c_cfg.steering_limits_rad

    rng = np.random.default_rng(42)
    extreme_cases = [
        np.zeros((10, 2)),
        np.full((10, 2), 1e9),
        np.full((10, 2), -1e9),
        np.tile([[1e308, 1e308], [-1e308, -1e308]], (5, 1)),
        np.column_stack([np.linspace(1.0, 10.0, 10), np.tile([100.0, -100.0], 5)]),
    ]
    random_cases = [rng.uniform(-500.0, 500.0, size=(10, 2)) for _ in range(200)]

    prev_accel = 0.0
    prev_steer = 0.0
    for idx, waypoints in enumerate(extreme_cases + random_cases):
        ego_speed = float(rng.uniform(0.0, 40.0)) if idx >= len(extreme_cases) else 25.0
        cmd = controller.step(waypoints, ego_speed=ego_speed)
        assert isinstance(cmd, ControlCommand)
        assert math.isfinite(cmd.acceleration)
        assert math.isfinite(cmd.steering)
        assert accel_min <= cmd.acceleration <= accel_max
        assert steer_min <= cmd.steering <= steer_max
        assert abs(cmd.acceleration - prev_accel) <= c_cfg.max_accel_delta_per_step + 1e-12
        assert abs(cmd.steering - prev_steer) <= c_cfg.max_steering_delta_per_step + 1e-12
        prev_accel, prev_steer = cmd.acceleration, cmd.steering

    controller.reset()
    zero_cmd = controller.step(_straight_waypoints(24.0), ego_speed=24.0)
    assert zero_cmd.acceleration == pytest.approx(0.0, abs=1e-9)
    assert zero_cmd.steering == pytest.approx(0.0, abs=1e-9)


def test_straight_waypoints_at_current_speed_produce_near_zero_commands():
    controller = PurePursuitController.from_config(load_controller_config(CONTROLLER_CONFIG_PATH))
    waypoints = _straight_waypoints(speed_mps=25.0)
    accel, steering = controller.step(waypoints, ego_speed=25.0)

    assert steering == pytest.approx(0.0, abs=1e-9)
    assert accel == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("lateral_sign", [1.0, -1.0])
def test_curved_waypoints_steer_with_correct_sign_for_installed_kinematics(lateral_sign):
    controller = PurePursuitController.from_config(load_controller_config(CONTROLLER_CONFIG_PATH))
    speed = 24.0
    dt = controller.config.dt
    t = np.arange(1, 11, dtype=np.float64) * dt
    # Smooth lane-change curve toward +y (right) or -y (left) in the ego frame.
    waypoints = np.column_stack([speed * t, lateral_sign * 4.0 * (t / t[-1]) ** 2])

    cmd = controller.step(waypoints, ego_speed=speed)
    assert math.copysign(1.0, cmd.steering) == lateral_sign
    assert abs(cmd.steering) > 1e-3

    # Verify against the installed highway-env Vehicle bicycle model.
    vehicle = Vehicle(road=None, position=[0.0, 0.0], heading=0.0, speed=speed)
    vehicle.act({"acceleration": cmd.acceleration, "steering": cmd.steering})
    vehicle.step(1.0 / 15.0)

    assert math.copysign(1.0, float(vehicle.position[1])) == lateral_sign
    assert math.copysign(1.0, float(vehicle.heading)) == lateral_sign


def test_speed_up_and_slow_down_waypoints():
    controller = PurePursuitController(ControllerConfig(max_accel_delta_per_step=5.0))

    faster_cmd = controller.step(_straight_waypoints(30.0), ego_speed=20.0)
    assert faster_cmd.acceleration > 0.0
    assert faster_cmd.steering == pytest.approx(0.0, abs=1e-9)

    controller.reset()
    slower_cmd = controller.step(_straight_waypoints(15.0), ego_speed=25.0)
    assert slower_cmd.acceleration < 0.0


def test_anti_windup_lets_acceleration_reverse_right_after_saturation():
    # Rate limit wide enough to swing across the whole range in one step, so only the
    # integrator decides the sign. With integral_limit=50 a wound-up integrator would add
    # ki * 50 = +10 m/s^2 and keep accelerating; with anti-windup it stays near zero.
    cfg = ControllerConfig(integral_limit=50.0, max_accel_delta_per_step=10.0)
    controller = PurePursuitController(cfg)
    for _ in range(50):
        sat_cmd = controller.step(_straight_waypoints(40.0), ego_speed=20.0)
        assert sat_cmd.acceleration == pytest.approx(cfg.acceleration_limits_mps2[1])

    reverse_cmd = controller.step(_straight_waypoints(19.0), ego_speed=20.0)
    assert reverse_cmd.acceleration < 0.0


def test_accel_rate_limit_caps_the_change_per_step():
    controller = PurePursuitController(ControllerConfig(max_accel_delta_per_step=5.0))
    first = controller.step(_straight_waypoints(40.0), ego_speed=10.0)
    assert first.acceleration == pytest.approx(5.0)
    # The requested command is -5 m/s^2, but +5 -> -5 is a 10 m/s^2 jump: only 0 is allowed.
    second = controller.step(_straight_waypoints(0.0), ego_speed=10.0)
    assert second.acceleration == pytest.approx(0.0)


def test_anti_windup_respects_rate_saturation():
    cfg = ControllerConfig(kp=0.2, ki=5.0, kd=0.0, max_accel_delta_per_step=0.5)
    controller = PurePursuitController(cfg)
    assert controller.step(_straight_waypoints(21.0), ego_speed=20.0).acceleration == pytest.approx(
        0.5
    )
    # Only the 0.3 m/s² contribution that fit in the previous command was integrated.
    assert controller.step(_straight_waypoints(20.0), ego_speed=20.0).acceleration == pytest.approx(
        0.3
    )


def test_measured_overspeed_still_commands_braking_at_target_speed_cap():
    controller = PurePursuitController(ControllerConfig(max_target_speed_mps=20.0))
    assert controller.step(_straight_waypoints(20.0), ego_speed=25.0).acceleration < 0.0


def test_lookahead_interpolates_even_with_an_extremely_distant_waypoint():
    controller = PurePursuitController()
    point, segment = controller.find_lookahead_point(np.array([[2.0, 0.0], [1e308, 1e308]]), 6.0)
    assert segment == 1
    assert math.hypot(*point) == pytest.approx(6.0)
    assert point[0] - point[1] == pytest.approx(2.0)


def test_short_polyline_inside_lookahead_follows_its_true_curvature():
    # At 2 m/s the 10 waypoints span 4 m, inside the 6 m minimum lookahead circle, so the
    # target is the last waypoint. Points lie on a circle of radius 20 m turning toward +y.
    radius = 20.0
    arc = np.arange(1, 11, dtype=np.float64) * 2.0 * 0.2
    theta = arc / radius
    waypoints = np.column_stack([radius * np.sin(theta), radius * (1.0 - np.cos(theta))])
    cfg = ControllerConfig(max_steering_delta_per_step=1.0)
    cmd = PurePursuitController(cfg).step(waypoints, ego_speed=2.0)
    assert cmd.steering == pytest.approx(math.atan(cfg.wheelbase_m / radius), rel=1e-6)


def test_to_env_action_round_trip_with_installed_continuous_action():
    cfg = load_controller_config(CONTROLLER_CONFIG_PATH)
    action_cfg = cfg["env"]["config"]["action"]

    with gym.make(cfg["env"]["id"], config=cfg["env"]["config"]) as wrapped:
        env = wrapped.unwrapped
        wrapped.reset(seed=1)

        test_pairs = [
            (0.0, 0.0),
            (-5.0, -math.pi / 4),
            (5.0, math.pi / 4),
            (2.35, -0.31),
            (-1.75, 0.42),
        ]
        for accel, steering in test_pairs:
            norm_action = to_env_action(accel, steering, action_cfg)
            assert norm_action.dtype == np.float32
            assert norm_action.shape == (2,)
            assert wrapped.action_space.contains(norm_action)

            decoded = env.action_type.get_action(norm_action)
            assert decoded["acceleration"] == pytest.approx(accel, abs=1e-5)
            assert decoded["steering"] == pytest.approx(steering, abs=1e-6)

        # Also support passing the ContinuousAction instance directly and clipping extremes.
        clipped = to_env_action(99.0, -99.0, env.action_type)
        np.testing.assert_allclose(clipped, np.array([1.0, -1.0], dtype=np.float32))

    # Asymmetric custom ranges round-trip cleanly too.
    asym_cfg = {
        "type": "ContinuousAction",
        "acceleration_range": [-6.0, 3.0],
        "steering_range": [-0.5, 0.7],
        "clip": False,
    }
    asym_env_cfg = {**cfg["env"]["config"], "action": asym_cfg}
    with gym.make(cfg["env"]["id"], config=asym_env_cfg) as wrapped:
        decoded = wrapped.unwrapped.action_type.get_action(to_env_action(-1.5, 0.1, asym_cfg))
        assert decoded["acceleration"] == pytest.approx(-1.5, abs=1e-6)
        assert decoded["steering"] == pytest.approx(0.1, abs=1e-6)
        action = to_env_action(99.0, -99.0, wrapped.unwrapped.action_type)
        assert wrapped.action_space.contains(action)
        np.testing.assert_array_equal(action, [1.0, -1.0])

    with pytest.raises(ValueError, match="finite"):
        to_env_action(float("nan"), 0.0, action_cfg)
