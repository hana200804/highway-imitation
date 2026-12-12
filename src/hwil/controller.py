"""Track ego-frame policy waypoints with pure-pursuit steering and PID speed control.

The policy predicts future positions in metres at ``dt``-second intervals in the
current ego frame (+x forward, +y right). The controller converts that trajectory
and the measured speed into physical actuator commands (m/s^2 and rad).
``to_env_action`` maps those commands to the float32 [-1, 1] simulator action space.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from highway_env import utils
from highway_env.envs.common.action import ContinuousAction
from highway_env.vehicle.kinematics import Vehicle

from hwil.config import Config, load_config

DEFAULT_WHEELBASE_M = float(Vehicle.LENGTH)
DEFAULT_MAX_SPEED_MPS = float(Vehicle.MAX_SPEED)
DEFAULT_ACCELERATION_RANGE = ContinuousAction.ACCELERATION_RANGE
DEFAULT_STEERING_RANGE = ContinuousAction.STEERING_RANGE


class ControlCommand(NamedTuple):
    """Physical low-level vehicle command in SI units."""

    acceleration: float  # Longitudinal acceleration [m/s^2]
    steering: float  # Front-wheel steering angle [rad] (+ turns toward +y / right)


@dataclass(frozen=True, slots=True)
class ControllerConfig:
    """Hyperparameters and physical limits for :class:`PurePursuitController`."""

    wheelbase_m: float = DEFAULT_WHEELBASE_M
    dt: float = 0.2
    min_lookahead_m: float = 6.0
    lookahead_gain_s: float = 0.5
    speed_window: int = 1
    max_target_speed_mps: float = DEFAULT_MAX_SPEED_MPS
    kp: float = 1.5
    ki: float = 0.2
    kd: float = 0.05
    integral_limit: float = 5.0
    acceleration_limits_mps2: tuple[float, float] = DEFAULT_ACCELERATION_RANGE
    steering_limits_rad: tuple[float, float] = DEFAULT_STEERING_RANGE
    max_accel_delta_per_step: float = 2.0
    max_steering_delta_per_step: float = 0.2

    def __post_init__(self) -> None:
        scalars = (
            self.wheelbase_m,
            self.dt,
            self.min_lookahead_m,
            self.lookahead_gain_s,
            self.speed_window,
            self.max_target_speed_mps,
            self.kp,
            self.ki,
            self.kd,
            self.integral_limit,
            self.max_accel_delta_per_step,
            self.max_steering_delta_per_step,
            *self.acceleration_limits_mps2,
            *self.steering_limits_rad,
        )
        if not all(map(math.isfinite, scalars)):
            raise ValueError("Controller settings must be finite")
        if self.wheelbase_m <= 0.0:
            raise ValueError("wheelbase_m must be positive")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.min_lookahead_m <= 0.0:
            raise ValueError("min_lookahead_m must be positive")
        if self.lookahead_gain_s < 0.0:
            raise ValueError("lookahead_gain_s must be non-negative")
        if self.speed_window < 0:
            raise ValueError("speed_window must be non-negative")
        if self.max_target_speed_mps <= 0.0:
            raise ValueError("max_target_speed_mps must be positive")
        if min(self.kp, self.ki, self.kd) < 0.0:
            raise ValueError("PID gains must be non-negative")
        if self.integral_limit < 0.0:
            raise ValueError("integral_limit must be non-negative")
        accel_min, accel_max = self.acceleration_limits_mps2
        if accel_min >= accel_max or not (accel_min <= 0.0 <= accel_max):
            raise ValueError("acceleration_limits_mps2 must span 0 with min < max")
        steer_min, steer_max = self.steering_limits_rad
        if steer_min >= steer_max or not (steer_min <= 0.0 <= steer_max):
            raise ValueError("steering_limits_rad must span 0 with min < max")
        if self.max_accel_delta_per_step <= 0.0:
            raise ValueError("max_accel_delta_per_step must be positive")
        if self.max_steering_delta_per_step <= 0.0:
            raise ValueError("max_steering_delta_per_step must be positive")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ControllerConfig:
        """Build a :class:`ControllerConfig` from either a root or ``controller`` dict."""
        section = mapping.get("controller", mapping)
        if not isinstance(section, Mapping):
            raise ValueError("controller configuration must be a mapping")
        seq = mapping.get("sequence")
        default_dt = float(seq["dt"]) if isinstance(seq, Mapping) and "dt" in seq else 0.2
        accel_limits = section.get("acceleration_limits_mps2", DEFAULT_ACCELERATION_RANGE)
        steer_limits = section.get("steering_limits_rad", DEFAULT_STEERING_RANGE)
        return cls(
            wheelbase_m=float(section.get("wheelbase_m", DEFAULT_WHEELBASE_M)),
            dt=float(section.get("dt", default_dt)),
            min_lookahead_m=float(section.get("min_lookahead_m", 6.0)),
            lookahead_gain_s=float(section.get("lookahead_gain_s", 0.5)),
            speed_window=int(section.get("speed_window", 1)),
            max_target_speed_mps=float(section.get("max_target_speed_mps", DEFAULT_MAX_SPEED_MPS)),
            kp=float(section.get("kp", 1.5)),
            ki=float(section.get("ki", 0.2)),
            kd=float(section.get("kd", 0.05)),
            integral_limit=float(section.get("integral_limit", 5.0)),
            acceleration_limits_mps2=(float(accel_limits[0]), float(accel_limits[1])),
            steering_limits_rad=(float(steer_limits[0]), float(steer_limits[1])),
            max_accel_delta_per_step=float(section.get("max_accel_delta_per_step", 2.0)),
            max_steering_delta_per_step=float(section.get("max_steering_delta_per_step", 0.2)),
        )


def load_controller_config(path: str | Path) -> Config:
    """Load controller and safety settings with at most one inheritance step."""
    path = Path(path)
    overrides = load_config(path)
    extends = overrides.pop("extends", None)
    if extends is None:
        return overrides
    return load_config(path.parent / extends, overrides=overrides)


class PurePursuitController:
    """Pure-pursuit lateral controller + anti-windup PID longitudinal speed controller."""

    def __init__(self, config: ControllerConfig | Mapping[str, Any] | None = None) -> None:
        if config is None:
            self.config = ControllerConfig()
        elif isinstance(config, ControllerConfig):
            self.config = config
        elif isinstance(config, Mapping):
            self.config = ControllerConfig.from_mapping(config)
        else:
            raise TypeError(f"Unsupported controller config type: {type(config)!r}")

        self.reset()

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PurePursuitController:
        """Instantiate from a loaded YAML configuration dictionary."""
        return cls(ControllerConfig.from_mapping(config))

    def reset(self) -> None:
        """Reset episode-level PID integrator and command-rate state."""
        self._integral = 0.0
        self._prev_speed: float | None = None
        self._prev_accel = 0.0
        self._prev_steering = 0.0

    def lookahead_distance(self, ego_speed: float) -> float:
        """Compute speed-dependent lookahead distance ``max(min_ld, k * speed)``."""
        return max(
            self.config.min_lookahead_m,
            self.config.lookahead_gain_s * max(float(ego_speed), 0.0),
        )

    def find_lookahead_point(self, waypoints: np.ndarray, ld: float) -> tuple[np.ndarray, int]:
        """Locate the lookahead point on the polyline ``(0, 0) -> P_1 -> ... -> P_N``.

        Returns the interpolated 2D ego-frame point at Euclidean distance ``ld`` along
        the first polyline segment crossing radius ``ld`` (or the final waypoint if the
        entire polyline stays inside radius ``ld``) and the 0-based segment index.
        """
        prev = np.zeros(2, dtype=np.float64)
        for seg_idx in range(waypoints.shape[0]):
            curr = waypoints[seg_idx]
            if math.hypot(*curr) >= ld:
                # Solve the intersection in units of the lookahead radius.
                scale = max(np.abs(curr).max(), np.abs(prev).max())
                direction = curr / scale - prev / scale
                direction /= math.hypot(*direction)
                start = prev / ld
                along = float(start @ direction)
                distance = math.sqrt(max(0.0, along**2 + 1.0 - (start @ start))) - along
                return prev + (distance * ld) * direction, seg_idx
            prev = curr

        return waypoints[-1].copy(), waypoints.shape[0] - 1

    def target_speed(self, waypoints: np.ndarray, segment_index: int) -> float:
        """Estimate target speed [m/s] from waypoint chord spacing near the lookahead."""
        win = self.config.speed_window
        start = max(0, segment_index - win)
        stop = segment_index + win + 1
        previous = waypoints[start - 1] if start else np.zeros(2)
        # Unrepresentably large chords saturate at the target speed limit.
        with np.errstate(over="ignore"):
            deltas = np.diff(waypoints[start:stop], axis=0, prepend=previous[None, :])
            speeds = np.hypot(deltas[:, 0], deltas[:, 1]) / self.config.dt
        return float(np.minimum(speeds, self.config.max_target_speed_mps).mean())

    def step(self, waypoints: np.ndarray, ego_speed: float) -> ControlCommand:
        """Convert ego-frame waypoints ``(N, 2)`` and ``ego_speed`` to physical actuators."""
        pts = np.asarray(waypoints)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 1:
            raise ValueError(f"Expected waypoints of shape (N, 2) with N >= 1, got {pts.shape}")
        if np.iscomplexobj(pts):
            raise ValueError("Waypoints must contain real coordinates")
        pts = pts.astype(np.float64, copy=False)
        if not np.isfinite(pts).all() or not math.isfinite(ego_speed):
            raise ValueError("Waypoints and ego_speed must contain only finite values")

        cfg = self.config
        speed = float(ego_speed)
        ld = self.lookahead_distance(speed)
        target_pt, seg_idx = self.find_lookahead_point(pts, ld)

        # A short path ends inside the lookahead circle, so use the actual target distance.
        pt_norm = math.hypot(*target_pt)
        if pt_norm < 1e-9:
            raw_steering = 0.0
        else:
            alpha = math.atan2(float(target_pt[1]), float(target_pt[0]))
            raw_steering = math.atan2(2.0 * cfg.wheelbase_m * math.sin(alpha), pt_norm)

        # Differentiate measured speed to avoid derivative kick when predictions change.
        desired_speed = self.target_speed(pts, seg_idx)
        error = desired_speed - speed
        derivative = 0.0 if self._prev_speed is None else -(speed - self._prev_speed) / cfg.dt
        candidate_integral = float(
            np.clip(
                self._integral + error * cfg.dt,
                -cfg.integral_limit,
                cfg.integral_limit,
            )
        )
        accel_min = max(
            cfg.acceleration_limits_mps2[0], self._prev_accel - cfg.max_accel_delta_per_step
        )
        accel_max = min(
            cfg.acceleration_limits_mps2[1], self._prev_accel + cfg.max_accel_delta_per_step
        )
        accel = cfg.kp * error + cfg.ki * self._integral + cfg.kd * derivative
        if cfg.ki > 0.0:
            # Integrate only as far as the available command range, while allowing unwind.
            change = cfg.ki * (candidate_integral - self._integral)
            updated = float(np.clip(accel + change, min(accel, accel_min), max(accel, accel_max)))
            self._integral += (updated - accel) / cfg.ki
            accel = updated
        self._prev_speed = speed

        steer_min = max(
            cfg.steering_limits_rad[0], self._prev_steering - cfg.max_steering_delta_per_step
        )
        steer_max = min(
            cfg.steering_limits_rad[1], self._prev_steering + cfg.max_steering_delta_per_step
        )
        self._prev_accel = float(np.clip(accel, accel_min, accel_max))
        self._prev_steering = float(np.clip(raw_steering, steer_min, steer_max))
        return ControlCommand(self._prev_accel, self._prev_steering)

    compute_command = step
    __call__ = step


def _normalise_action(value: float, bounds: tuple[float, float]) -> float:
    low, high = bounds
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(f"Action range must have finite low < high, got {bounds!r}")
    return utils.lmap(float(np.clip(value, low, high)), bounds, (-1.0, 1.0))


def to_env_action(
    accel: float,
    steering: float,
    action_config: Mapping[str, Any] | ContinuousAction | None = None,
) -> np.ndarray:
    """Map physical ``(accel [m/s^2], steering [rad])`` to normalised ``[-1, 1]`` action.

    Inverts ``highway_env.utils.lmap(a, [-1, 1], range)`` as implemented in
    ``highway_env.envs.common.action.ContinuousAction.get_action``.
    """
    if not (math.isfinite(accel) and math.isfinite(steering)):
        raise ValueError(
            f"Physical commands must be finite, got accel={accel!r}, steering={steering!r}"
        )

    if isinstance(action_config, ContinuousAction):
        accel_range = action_config.acceleration_range
        steer_range = action_config.steering_range
        longitudinal = action_config.longitudinal
        lateral = action_config.lateral
    else:
        cfg = {} if action_config is None else action_config
        if not isinstance(cfg, Mapping):
            raise TypeError(
                f"action_config must be a mapping or ContinuousAction, got {type(cfg)!r}"
            )
        action_type = cfg.get("type", "ContinuousAction")
        if action_type != "ContinuousAction":
            raise ValueError(
                f"to_env_action requires ContinuousAction config, got type={action_type!r}"
            )
        accel_range = cfg.get("acceleration_range") or DEFAULT_ACCELERATION_RANGE
        steer_range = cfg.get("steering_range") or DEFAULT_STEERING_RANGE
        longitudinal = bool(cfg.get("longitudinal", True))
        lateral = bool(cfg.get("lateral", True))

    if not longitudinal and not lateral:
        raise ValueError("Either longitudinal and/or lateral control must be enabled")

    values: list[float] = []
    if longitudinal:
        values.append(_normalise_action(float(accel), accel_range))
    if lateral:
        values.append(_normalise_action(float(steering), steer_range))

    return np.asarray(values, dtype=np.float32)
