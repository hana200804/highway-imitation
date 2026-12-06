"""DAgger expert annotations, per-step mixing, and dataset aggregation."""

from copy import deepcopy
from dataclasses import dataclass
from random import Random

import numpy as np
from gymnasium import Env
from highway_env.envs.common.abstract import AbstractEnv

from hwil.data import install_idm_ego


@dataclass(frozen=True)
class ExpertLabel:
    """A counterfactual future and the expert's first applied physical command."""

    future: np.ndarray  # [N, 6] world-frame x, y, heading, speed, vx, vy.
    action: np.ndarray  # [2] acceleration in m/s² and steering in radians.
    valid: bool  # True if the cloned expert completed the horizon without a crash.


def clone_environment(env: Env) -> AbstractEnv:
    """Clone the live simulator, excluding Gym wrappers and resetting rendering."""
    clone = deepcopy(env.unwrapped)
    # HighwayEnv.__deepcopy__ omits the viewer and video wrapper. Headless mode
    # also keeps step() from opening a new viewer on a human-rendered source.
    clone.render_mode = None
    return clone


def expert_label(env: Env, prediction_steps: int = 10) -> ExpertLabel:
    """Evaluate IDM/MOBIL from the current live state on an independent clone."""
    if prediction_steps < 1:
        raise ValueError("prediction_steps must be positive")
    if env.unwrapped.vehicle.crashed:
        raise ValueError("Cannot query the expert after the live ego has crashed")

    clone = clone_environment(env)
    original = clone.vehicle
    expert = install_idm_ego(clone)
    expert.impact = original.impact
    expert.MIN_SPEED, expert.MAX_SPEED = original.MIN_SPEED, original.MAX_SPEED
    future = np.empty((prediction_steps, 6), dtype=np.float32)
    initial_action = None
    step_expert = expert.step

    def capture_first_step(dt: float) -> None:
        nonlocal initial_action
        step_expert(dt)
        if initial_action is None:
            initial_action = np.array(
                [expert.action["acceleration"], expert.action["steering"]], dtype=np.float32
            )

    # The road calls IDM/MOBIL at the simulation rate. Capture the action after
    # clipping on its first substep without asking IDM/MOBIL to act twice.
    expert.step = capture_first_step
    valid = True
    for index in range(prediction_steps):
        clone.step(None)
        if index == 0:
            del expert.step
        future[index] = (*expert.position, expert.heading, expert.speed, *expert.velocity)
        valid = valid and not expert.crashed
    if initial_action is None:
        raise ValueError("The clone must advance at least one simulation substep per policy step")
    return ExpertLabel(future, initial_action, valid)


def expert_relabel(env: Env, prediction_steps: int = 10) -> np.ndarray:
    """Return world-frame expert ego states for t+1 through t+N.

    Use expert_label to also obtain the first command and check whether the
    expert branch completed the horizon without a collision.
    """
    return expert_label(env, prediction_steps).future


def beta_schedule(iteration: int, beta0: float, decay: float) -> float:
    """Return beta0 * decay**iteration; iteration zero is the original expert data."""
    if iteration < 0 or not 0.0 <= beta0 <= 1.0 or not 0.0 <= decay <= 1.0:
        raise ValueError("Require a nonnegative iteration and beta0 and decay in [0, 1]")
    return float(beta0 * decay**iteration)


def mixed_action[T](
    expert_action: T, learner_action: T, beta: float, rng: Random | np.random.Generator
) -> T:
    """Choose one command per policy step so expert interventions can occur mid-episode."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    return expert_action if rng.random() < beta else learner_action
