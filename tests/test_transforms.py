import subprocess
import sys

import numpy as np
import pytest

from hwil.transforms import (
    ego_to_world,
    heading_ego_to_world,
    heading_world_to_ego,
    vectors_ego_to_world,
    vectors_world_to_ego,
    world_to_ego,
    wrap_angle,
)


def test_round_trip_world_ego_world_random_poses_and_near_pi():
    rng = np.random.default_rng(20260301)
    num_samples = 2_000

    points_world = rng.uniform(low=[-500.0, -50.0], high=[10_000.0, 50.0], size=(num_samples, 2))
    ego_xy = rng.uniform(low=[0.0, -10.0], high=[10_000.0, 20.0], size=(num_samples, 2))

    # Mix uniform headings with headings tightly clustered around +/-pi.
    general_headings = rng.uniform(-np.pi, np.pi, size=num_samples // 2)
    near_pos_pi = np.pi - rng.uniform(0.0, 1e-6, size=num_samples // 4)
    near_neg_pi = -np.pi + rng.uniform(
        0.0, 1e-6, size=num_samples - len(general_headings) - len(near_pos_pi)
    )
    ego_heading = np.concatenate([general_headings, near_pos_pi, near_neg_pi])
    rng.shuffle(ego_heading)

    points_ego = world_to_ego(points_world, ego_xy, ego_heading)
    recovered_world = ego_to_world(points_ego, ego_xy, ego_heading)

    assert points_ego.dtype == np.float64
    assert recovered_world.dtype == np.float64
    np.testing.assert_allclose(recovered_world, points_world, rtol=0.0, atol=1e-11)

    # Reverse direction ego -> world -> ego also equals identity.
    roundtrip_ego = world_to_ego(ego_to_world(points_ego, ego_xy, ego_heading), ego_xy, ego_heading)
    np.testing.assert_allclose(roundtrip_ego, points_ego, rtol=0.0, atol=1e-11)


@pytest.mark.parametrize(
    "ego_xy,ego_heading,distance",
    [
        ([100.0, 4.0], 0.0, 15.5),
        ([250.0, 8.0], np.pi / 2, 12.0),
        ([-30.0, 2.5], -np.pi / 3, 7.25),
        ([1_200.0, 12.0], np.pi, 20.0),
        ([500.0, 0.0], -np.pi + 1e-7, 9.0),
    ],
)
def test_point_straight_ahead_and_on_plus_y_side(ego_xy, ego_heading, distance):
    origin = np.asarray(ego_xy, dtype=np.float64)
    forward_unit = np.array([np.cos(ego_heading), np.sin(ego_heading)])
    # World +y rotated with ego (+y points to ego's right-hand side in HighwayEnv).
    right_unit = np.array([-np.sin(ego_heading), np.cos(ego_heading)])

    ahead_world = origin + distance * forward_unit
    right_world = origin + distance * right_unit

    np.testing.assert_allclose(world_to_ego(origin, origin, ego_heading), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        world_to_ego(ahead_world, origin, ego_heading),
        [distance, 0.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        world_to_ego(right_world, origin, ego_heading),
        [0.0, distance],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ego_to_world([distance, 0.0], origin, ego_heading),
        ahead_world,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ego_to_world([0.0, distance], origin, ego_heading),
        right_world,
        atol=1e-12,
    )


def test_heading_wrap_around_and_round_trip():
    raw = np.array(
        [
            0.0,
            np.pi,
            -np.pi,
            3.0 * np.pi,
            -3.0 * np.pi,
            np.nextafter(-np.pi, -np.inf),
            2.0 * np.pi + 0.25,
            -2.0 * np.pi - 0.25,
        ]
    )
    wrapped = wrap_angle(raw)

    assert wrapped.dtype == np.float64
    assert np.all(wrapped >= -np.pi)
    assert np.all(wrapped < np.pi)
    np.testing.assert_allclose(
        wrapped[[0, 1, 2, 6, 7]], [0.0, -np.pi, -np.pi, 0.25, -0.25], atol=1e-12
    )

    # Small angular difference across the +/-pi branch cut.
    ego_h = np.pi - 0.05
    other_h = -np.pi + 0.07  # 0.12 rad counter-clockwise (toward +y) ahead of ego_h
    rel = heading_world_to_ego(other_h, ego_h)
    np.testing.assert_allclose(rel, 0.12, atol=1e-12)
    np.testing.assert_allclose(heading_ego_to_world(rel, ego_h), other_h, atol=1e-12)

    # Randomised round-trip over [-4*pi, 4*pi].
    rng = np.random.default_rng(77)
    world_h = rng.uniform(-4.0 * np.pi, 4.0 * np.pi, size=1_000)
    ref_h = rng.uniform(-np.pi, np.pi, size=1_000)
    ego_rel = heading_world_to_ego(world_h, ref_h)
    world_rec = heading_ego_to_world(ego_rel, ref_h)
    assert np.all((ego_rel >= -np.pi) & (ego_rel < np.pi))
    assert np.all((world_rec >= -np.pi) & (world_rec < np.pi))
    np.testing.assert_allclose(wrap_angle(world_rec - world_h), 0.0, atol=1e-12)


def test_velocity_rotation_preserves_norm_and_ignores_position():
    rng = np.random.default_rng(99)
    velocities_world = rng.normal(loc=0.0, scale=20.0, size=(500, 2)).astype(np.float32)
    ego_headings = rng.uniform(-np.pi, np.pi, size=500)

    velocities_ego = vectors_world_to_ego(velocities_world, ego_headings)
    recovered = vectors_ego_to_world(velocities_ego, ego_headings)

    assert velocities_ego.dtype == np.float64
    world_norms = np.linalg.norm(velocities_world.astype(np.float64), axis=-1)
    ego_norms = np.linalg.norm(velocities_ego, axis=-1)
    np.testing.assert_allclose(ego_norms, world_norms, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(recovered, velocities_world.astype(np.float64), rtol=0.0, atol=1e-12)

    # Ego moving along its own heading at speed v has ego velocity (+v, 0).
    speed = 24.5
    heading = -0.35
    ego_vel_world = speed * np.array([np.cos(heading), np.sin(heading)])
    np.testing.assert_allclose(
        vectors_world_to_ego(ego_vel_world, heading), [speed, 0.0], atol=1e-12
    )


def test_batch_shapes_broadcasting_and_current_pose_anchoring():
    rng = np.random.default_rng(1234)
    t_steps, m_neighbors = 5, 8

    neighbor_xy = rng.uniform(0.0, 500.0, size=(t_steps, m_neighbors, 2)).astype(np.float32)
    neighbor_vel = rng.uniform(-30.0, 30.0, size=(t_steps, m_neighbors, 2)).astype(np.float32)
    neighbor_heading = rng.uniform(-np.pi, np.pi, size=(t_steps, m_neighbors)).astype(np.float32)

    # Case 1: Single current ego pose (last history frame t_0) broadcast across (T, M, 2).
    current_ego_xy = np.array([220.0, 4.0], dtype=np.float32)
    current_ego_heading = np.float32(-0.15)

    rel_xy = world_to_ego(neighbor_xy, current_ego_xy, current_ego_heading)
    rel_vel = vectors_world_to_ego(neighbor_vel, current_ego_heading)
    rel_h = heading_world_to_ego(neighbor_heading, current_ego_heading)

    assert rel_xy.shape == (t_steps, m_neighbors, 2)
    assert rel_vel.shape == (t_steps, m_neighbors, 2)
    assert rel_h.shape == (t_steps, m_neighbors)
    np.testing.assert_allclose(
        ego_to_world(rel_xy, current_ego_xy, current_ego_heading),
        neighbor_xy.astype(np.float64),
        atol=1e-11,
    )
    for t in range(t_steps):
        for m in range(m_neighbors):
            np.testing.assert_allclose(
                rel_xy[t, m],
                world_to_ego(neighbor_xy[t, m], current_ego_xy, current_ego_heading),
                atol=1e-12,
            )

    # Case 2: Per-frame ego poses (T, 1, 2) and (T, 1) broadcast over M neighbors.
    per_step_ego_xy = rng.uniform(0.0, 500.0, size=(t_steps, 1, 2))
    per_step_ego_h = rng.uniform(-np.pi, np.pi, size=(t_steps, 1))
    per_step_rel = world_to_ego(neighbor_xy, per_step_ego_xy, per_step_ego_h)
    assert per_step_rel.shape == (t_steps, m_neighbors, 2)
    np.testing.assert_allclose(
        ego_to_world(per_step_rel, per_step_ego_xy, per_step_ego_h),
        neighbor_xy.astype(np.float64),
        atol=1e-11,
    )


def test_invalid_shapes_raise_value_error_and_no_torch_imported():
    with pytest.raises(ValueError, match="points_xy"):
        world_to_ego([1.0, 2.0, 3.0], [0.0, 0.0], 0.0)
    with pytest.raises(ValueError, match="ego_xy"):
        ego_to_world([1.0, 2.0], 0.0, 0.0)
    with pytest.raises(ValueError, match="vectors_xy"):
        vectors_world_to_ego(np.zeros((4, 3)), 0.0)

    # Verify hwil.transforms does not import torch at runtime.
    subprocess.run(
        [sys.executable, "-c", "import sys, hwil.transforms; assert 'torch' not in sys.modules"],
        check=True,
    )
