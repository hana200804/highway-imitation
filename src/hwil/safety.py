"""Validate policy waypoint predictions and emit a safe fallback command on rejection."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from hwil.controller import DEFAULT_MAX_SPEED_MPS, ControlCommand

_CLOCK_SKEW_TOLERANCE_S = 1e-6


class SafetyReason(StrEnum):
    """Enumerated outcome of :meth:`SafetyLayer.check`."""

    OK = "OK"
    NAN_OR_INF = "NAN_OR_INF"
    BAD_SHAPE = "BAD_SHAPE"
    INFEASIBLE_SPEED = "INFEASIBLE_SPEED"
    INFEASIBLE_ACCEL = "INFEASIBLE_ACCEL"
    INFEASIBLE_LATERAL_JUMP = "INFEASIBLE_LATERAL_JUMP"
    BACKWARDS = "BACKWARDS"
    STALE_OBSERVATION = "STALE_OBSERVATION"


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    """Result of validating one policy waypoint prediction."""

    accepted: bool
    reason: SafetyReason
    fallback: ControlCommand

    @property
    def fallback_command(self) -> ControlCommand:
        """Alias for :attr:`fallback`."""
        return self.fallback


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    """Thresholds and fallback actuator values for :class:`SafetyLayer`."""

    num_waypoints: int = 10
    dt: float = 0.2
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS
    max_accel_mps2: float = 10.0
    max_lateral_step_m: float = 3.0
    min_forward_step_m: float = -0.05
    max_obs_age_s: float = 0.3
    fallback_acceleration_mps2: float = -2.0
    fallback_steering_rad: float = 0.0

    def __post_init__(self) -> None:
        scalars = (
            self.dt,
            self.max_speed_mps,
            self.max_accel_mps2,
            self.max_lateral_step_m,
            self.min_forward_step_m,
            self.max_obs_age_s,
            self.fallback_acceleration_mps2,
            self.fallback_steering_rad,
        )
        if not all(map(math.isfinite, scalars)):
            raise ValueError("Safety settings must be finite")
        if self.num_waypoints < 2:
            raise ValueError("num_waypoints must be at least 2 to check consecutive speeds")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.max_speed_mps <= 0.0:
            raise ValueError("max_speed_mps must be positive")
        if self.max_accel_mps2 <= 0.0:
            raise ValueError("max_accel_mps2 must be positive")
        if self.max_lateral_step_m <= 0.0:
            raise ValueError("max_lateral_step_m must be positive")
        if self.max_obs_age_s < 0.0:
            raise ValueError("max_obs_age_s must be non-negative")
        if self.fallback_acceleration_mps2 > 0.0:
            raise ValueError("Fallback acceleration must be non-positive")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> SafetyConfig:
        """Build a :class:`SafetyConfig` from either a root or ``safety`` dict."""
        section = mapping.get("safety", mapping)
        if not isinstance(section, Mapping):
            raise ValueError("safety configuration must be a mapping")
        seq = mapping.get("sequence")
        default_n = (
            int(seq["prediction_steps"])
            if isinstance(seq, Mapping) and "prediction_steps" in seq
            else 10
        )
        default_dt = float(seq["dt"]) if isinstance(seq, Mapping) and "dt" in seq else 0.2
        return cls(
            num_waypoints=int(section.get("num_waypoints", default_n)),
            dt=float(section.get("dt", default_dt)),
            max_speed_mps=float(section.get("max_speed_mps", DEFAULT_MAX_SPEED_MPS)),
            max_accel_mps2=float(section.get("max_accel_mps2", 10.0)),
            max_lateral_step_m=float(section.get("max_lateral_step_m", 3.0)),
            min_forward_step_m=float(section.get("min_forward_step_m", -0.05)),
            max_obs_age_s=float(section.get("max_obs_age_s", 0.3)),
            fallback_acceleration_mps2=float(section.get("fallback_acceleration_mps2", -2.0)),
            fallback_steering_rad=float(section.get("fallback_steering_rad", 0.0)),
        )


class SafetyLayer:
    """Kinematic, numerical, and freshness gate over ego-frame policy waypoints."""

    def __init__(self, config: SafetyConfig | Mapping[str, Any] | None = None) -> None:
        if config is None:
            self.config = SafetyConfig()
        elif isinstance(config, SafetyConfig):
            self.config = config
        elif isinstance(config, Mapping):
            self.config = SafetyConfig.from_mapping(config)
        else:
            raise TypeError(f"Unsupported safety config type: {type(config)!r}")

        self._fallback = ControlCommand(
            acceleration=self.config.fallback_acceleration_mps2,
            steering=self.config.fallback_steering_rad,
        )
        self.counts: Counter[SafetyReason] = Counter()

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> SafetyLayer:
        """Instantiate from a loaded YAML configuration dictionary."""
        return cls(SafetyConfig.from_mapping(config))

    @property
    def fallback_command(self) -> ControlCommand:
        """Configured braking command before adjustment for measured speed."""
        return self._fallback

    def fallback_for_speed(self, speed: float | None) -> ControlCommand:
        """Return fallback braking without requesting reverse motion from a known speed."""
        if speed is None or not math.isfinite(speed):
            return self._fallback
        acceleration = max(self._fallback.acceleration, -max(speed, 0.0) / self.config.dt)
        return ControlCommand(acceleration, self._fallback.steering)

    @property
    def total_checks(self) -> int:
        """Total number of :meth:`check` evaluations recorded since initialization/reset."""
        return sum(self.counts.values())

    @property
    def rejected_checks(self) -> int:
        """Total number of rejected predictions across all failure reasons."""
        return self.total_checks - self.counts[SafetyReason.OK]

    def counts_by_reason(self) -> dict[str, int]:
        """Return a complete ordered dictionary of counts for all :class:`SafetyReason` keys."""
        return {reason.value: int(self.counts[reason]) for reason in SafetyReason}

    def reset_counts(self) -> None:
        """Clear accumulated decision counts."""
        self.counts.clear()

    reset = reset_counts

    def check(
        self,
        waypoints: np.ndarray,
        obs_timestamp: float,
        now: float,
        ego_speed: float,
    ) -> SafetyDecision:
        """Validate ``(N, 2)`` ego-frame waypoints and update reason counters.

        Checks run in this order and the first failure wins: shape, finiteness (waypoints,
        timestamps, ``ego_speed``), observation age, then per step in time order: backwards
        motion, lateral jump, chord speed, implied acceleration. The acceleration of the first
        step is measured against ``ego_speed``; later steps against the previous chord speed.
        """
        try:
            speed = float(ego_speed)
        except (TypeError, ValueError, OverflowError):
            speed = math.nan
        reason = self._rejection_reason(waypoints, obs_timestamp, now, speed)
        self.counts[reason] += 1
        fallback = self._fallback if reason is SafetyReason.OK else self.fallback_for_speed(speed)
        return SafetyDecision(reason is SafetyReason.OK, reason, fallback)

    def _rejection_reason(
        self, waypoints: np.ndarray, obs_timestamp: float, now: float, speed: float
    ) -> SafetyReason:
        cfg = self.config
        try:
            pts = np.asarray(waypoints)
            if pts.shape != (cfg.num_waypoints, 2) or np.iscomplexobj(pts):
                return SafetyReason.BAD_SHAPE
            pts = pts.astype(np.float64, copy=False)
        except (TypeError, ValueError, OverflowError):
            return SafetyReason.BAD_SHAPE

        try:
            obs_ts = float(obs_timestamp)
            now_ts = float(now)
        except (TypeError, ValueError, OverflowError):
            return SafetyReason.NAN_OR_INF

        if not (
            np.isfinite(pts).all()
            and math.isfinite(obs_ts)
            and math.isfinite(now_ts)
            and math.isfinite(speed)
        ):
            return SafetyReason.NAN_OR_INF

        obs_age = now_ts - obs_ts
        if not -_CLOCK_SKEW_TOLERANCE_S <= obs_age <= cfg.max_obs_age_s + _CLOCK_SKEW_TOLERANCE_S:
            return SafetyReason.STALE_OBSERVATION

        # An overflowing displacement still exceeds a physical limit.
        with np.errstate(over="ignore"):
            steps = np.diff(pts, axis=0, prepend=[[0.0, 0.0]])
        previous_speed = speed
        for step_idx, (dx, dy) in enumerate(steps):
            if dx < cfg.min_forward_step_m:
                return SafetyReason.BACKWARDS
            if abs(dy) > cfg.max_lateral_step_m:
                return SafetyReason.INFEASIBLE_LATERAL_JUMP
            step_speed = math.hypot(dx, dy) / cfg.dt
            if step_speed > cfg.max_speed_mps and not math.isclose(
                step_speed, cfg.max_speed_mps, rel_tol=1e-6
            ):
                return SafetyReason.INFEASIBLE_SPEED
            # The first chord measures mean speed half a timestep after the current speed.
            interval = cfg.dt / 2 if step_idx == 0 else cfg.dt
            if abs(step_speed - previous_speed) > cfg.max_accel_mps2 * interval:
                return SafetyReason.INFEASIBLE_ACCEL
            previous_speed = step_speed

        return SafetyReason.OK
