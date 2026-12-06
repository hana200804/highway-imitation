"""Coordinate transforms between the HighwayEnv world frame and the ego frame.

Coordinate frames
-----------------
World frame (verified in ``highway_env.road.road.RoadNetwork.straight_road_network``,
``highway_env.road.lane.StraightLane``, and ``highway_env.vehicle.objects.RoadObject``):
- ``+x`` points along the straight highway in the direction of travel (meters).
- ``+y`` increases toward the right-hand lanes, matching screen coordinates where ``+y``
  points downward (meters; default 4-lane centers lie at ``y = 0, 4, 8, 12``).
- ``heading`` (radians) is measured from ``+x`` toward ``+y``, so a vehicle with heading
  ``psi`` has unit forward vector ``(cos(psi), sin(psi))``.

Ego frame:
- Origin ``(0, 0)`` is placed at the ego vehicle center at the **current** frame ``t_0``
  (the last frame of the ``K``-step observation history).
- ``+x`` points straight ahead along the current ego heading:
  ``u_x = (cos(psi_0), sin(psi_0))``.
- ``+y`` is the world's ``+y`` axis rotated with the ego by ``psi_0``, pointing toward the
  ego's right-hand side: ``u_y = (-sin(psi_0), cos(psi_0))``.
- Handedness: the 2D basis transform ``R(psi_0) = [[cos(psi_0), -sin(psi_0)],
  [sin(psi_0), cos(psi_0)]]`` is a proper rotation in ``SO(2)`` (``det R = +1``). In 3D,
  ``(+x forward, +y right, +z down)`` forms a **right-handed** Forward-Right-Down (FRD)
  frame; viewed top-down against an upward ``+z`` axis, the ``(+x, +y)`` plane is
  **left-handed** (angles from ``+x`` toward ``+y`` rotate clockwise on screen).
- Temporal anchoring rule: all ``K`` history frames (ego and neighbor states) and all
  ``N`` target future ego waypoints in a sample are expressed relative to the **single
  current ego pose** at ``t_0``, never future poses.

All computations run in ``float64`` using NumPy only (no PyTorch dependency) so subtracting
large longitudinal world coordinates preserves precision before any downstream cast.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_xy_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 2:
        raise ValueError(f"{name} must have shape (..., 2), got {arr.shape}")
    return arr


def wrap_angle(angles: ArrayLike) -> NDArray[np.float64]:
    """Wrap angle(s) in radians onto the half-open interval ``[-pi, pi)``."""
    angles_f64 = np.asarray(angles, dtype=np.float64)
    wrapped = (angles_f64 + np.pi) % (2.0 * np.pi) - np.pi
    # Values 1 ULP below -pi wrap to +pi under floating-point modulo; fold +pi onto -pi.
    return np.where(wrapped == np.pi, -np.pi, wrapped)


def vectors_world_to_ego(
    vectors_xy: ArrayLike,
    ego_heading: ArrayLike,
) -> NDArray[np.float64]:
    """Rotate 2D vectors (e.g. velocities) from the world frame into the ego frame.

    Applies rotation by ``-ego_heading`` with no translation. Leading dimensions of
    ``vectors_xy`` ``(..., 2)`` and ``ego_heading`` ``(...)`` follow NumPy broadcasting.
    """
    vec = _as_xy_array(vectors_xy, "vectors_xy")
    heading = np.asarray(ego_heading, dtype=np.float64)
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    vx = vec[..., 0]
    vy = vec[..., 1]
    vx_ego = vx * cos_h + vy * sin_h
    vy_ego = -vx * sin_h + vy * cos_h
    return np.stack((vx_ego, vy_ego), axis=-1)


def vectors_ego_to_world(
    vectors_xy: ArrayLike,
    ego_heading: ArrayLike,
) -> NDArray[np.float64]:
    """Rotate 2D vectors from the ego frame back into the world frame."""
    vec = _as_xy_array(vectors_xy, "vectors_xy")
    heading = np.asarray(ego_heading, dtype=np.float64)
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    vx_ego = vec[..., 0]
    vy_ego = vec[..., 1]
    vx_world = vx_ego * cos_h - vy_ego * sin_h
    vy_world = vx_ego * sin_h + vy_ego * cos_h
    return np.stack((vx_world, vy_world), axis=-1)


def world_to_ego(
    points_xy: ArrayLike,
    ego_xy: ArrayLike,
    ego_heading: ArrayLike,
) -> NDArray[np.float64]:
    """Transform 2D positions from the world frame into the ego frame.

    Subtracts ``ego_xy`` in ``float64`` and rotates by ``-ego_heading``. ``points_xy`` and
    ``ego_xy`` have shape ``(..., 2)`` and ``ego_heading`` has shape ``(...)``, all
    broadcastable under standard NumPy rules.
    """
    pts = _as_xy_array(points_xy, "points_xy")
    origin = _as_xy_array(ego_xy, "ego_xy")
    delta = pts - origin
    return vectors_world_to_ego(delta, ego_heading)


def ego_to_world(
    points_xy: ArrayLike,
    ego_xy: ArrayLike,
    ego_heading: ArrayLike,
) -> NDArray[np.float64]:
    """Transform 2D positions from the ego frame back into the world frame."""
    pts = _as_xy_array(points_xy, "points_xy")
    origin = _as_xy_array(ego_xy, "ego_xy")
    rotated = vectors_ego_to_world(pts, ego_heading)
    return rotated + origin


def heading_world_to_ego(
    heading: ArrayLike,
    ego_heading: ArrayLike,
) -> NDArray[np.float64]:
    """Express world-frame heading(s) relative to ``ego_heading`` in ``[-pi, pi)``."""
    h = np.asarray(heading, dtype=np.float64)
    ego_h = np.asarray(ego_heading, dtype=np.float64)
    return wrap_angle(h - ego_h)


def heading_ego_to_world(
    heading: ArrayLike,
    ego_heading: ArrayLike,
) -> NDArray[np.float64]:
    """Convert ego-relative heading(s) back to the world frame in ``[-pi, pi)``."""
    h = np.asarray(heading, dtype=np.float64)
    ego_h = np.asarray(ego_heading, dtype=np.float64)
    return wrap_angle(h + ego_h)
