from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest
from highway_env.envs.highway_env import HighwayEnv
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle

from hwil._dagger_road import optimize_relabel_road
from hwil.dagger import expert_label


def _compare_relabels(env):
    full = expert_label(env, optimize=False)
    optimized = expert_label(env)
    np.testing.assert_array_equal(optimized.future, full.future)
    np.testing.assert_array_equal(optimized.action, full.action)
    assert optimized.valid == full.valid
    return optimized


@pytest.mark.parametrize(("seed", "vehicles", "density"), [(1000, 50, 1.0), (1009, 75, 1.6)])
def test_relabelling_matches_full_clone_at_recorded_states(seed, vehicles, density):
    with gym.make(
        "highway-v0",
        config={
            "action": {"type": "ContinuousAction"},
            "policy_frequency": 5,
            "vehicles_count": vehicles,
            "vehicles_density": density,
        },
    ) as env:
        assert isinstance(env.unwrapped, HighwayEnv)
        env.reset(seed=seed)
        for step in range(13):
            if step in (0, 4, 12):
                original_positions = np.stack([v.position for v in env.unwrapped.road.vehicles])
                original_rng = deepcopy(env.unwrapped.np_random.bit_generator.state)
                _compare_relabels(env)
                np.testing.assert_array_equal(
                    [v.position for v in env.unwrapped.road.vehicles], original_positions
                )
                assert env.unwrapped.np_random.bit_generator.state == original_rng
            if step < 12:
                action = np.array([0.1, 0.02 * np.cos(step)], dtype=np.float32)
                _, _, terminated, truncated, _ = env.step(action)
                assert not terminated and not truncated


def test_collision_candidates_keep_intersections_and_pair_order():
    road = Road(RoadNetwork.straight_road_network(2))
    road.vehicles = [Vehicle(road, [80 + offset, 0], speed=20) for offset in (0, 4, 5)]
    original = deepcopy(road)
    optimize_relabel_road(road)
    assert type(road) is not Road
    original.step(1 / 15)
    road.step(1 / 15)
    assert all(vehicle.crashed for vehicle in road.vehicles)
    for expected, actual in zip(original.vehicles, road.vehicles, strict=True):
        np.testing.assert_array_equal(actual.impact, expected.impact)
        assert actual.crashed == expected.crashed


def test_neighbor_lookup_preserves_overlapping_lanes_and_tie_order():
    road = Road(RoadNetwork.straight_road_network(2))
    road.vehicles = [
        Vehicle(road, [x, y], speed=20)
        for x, y in [(80, 0), (80, 0), (80, 1), (75, 0), (75, 0), (90, 2)]
    ]
    lanes = [("0", "1", 0), ("0", "1", 1)]
    expected = [
        road.neighbour_vehicles(vehicle, lane) for vehicle in road.vehicles for lane in lanes
    ]
    optimize_relabel_road(road)
    actual = []

    def probe():
        actual.extend(
            road.neighbour_vehicles(vehicle, lane) for vehicle in road.vehicles for lane in lanes
        )

    road.vehicles[0].act = probe
    road.act()
    assert actual == expected
    # Lookups outside the act phase retain normal semantics and see movement.
    road.vehicles[2].position[0] += 1
    assert road.neighbour_vehicles(road.vehicles[0], lanes[0])[0] is road.vehicles[1]


def test_road_with_obstacles_uses_upstream_queries():
    road = Road(RoadNetwork.straight_road_network(2))
    road.vehicles.append(Vehicle(road, [80, 0]))
    road.objects.append(Obstacle(road, [95, 0]))
    assert not optimize_relabel_road(road)
    assert type(road) is Road


def test_parallel_lane_lookup_matches_upstream_at_ties_and_beyond_endpoints():
    road = Road(RoadNetwork.straight_road_network(3))
    road.vehicles.append(Vehicle(road, [80, 0]))
    original = deepcopy(road.network)
    assert optimize_relabel_road(road)
    for x in (-5, 70, 10005):
        for y in (0, 2, np.nextafter(2, np.inf), 4, 6, 15):
            for heading in (None, 0, np.pi / 2):
                position = np.array([x, y])
                expected = original.get_closest_lane_index(position, heading)
                assert road.network.get_closest_lane_index(position, heading) == expected


def test_shuffled_observations_still_run_the_full_environment_step(monkeypatch):
    with gym.make(
        "highway-v0",
        config={
            "action": {"type": "ContinuousAction"},
            "observation": {"type": "Kinematics", "order": "shuffled"},
            "policy_frequency": 5,
            "vehicles_count": 5,
        },
    ) as env:
        env.reset(seed=12)
        original_step = HighwayEnv.step
        rng_states = []

        def record_rng(self, action):
            rng_states.append(deepcopy(self.np_random.bit_generator.state))
            return original_step(self, action)

        monkeypatch.setattr(HighwayEnv, "step", record_rng)
        _compare_relabels(env)
        assert len(rng_states) == 20
        assert rng_states[:10] == rng_states[10:]
        assert rng_states[0] != rng_states[1]
