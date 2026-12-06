"""Exact road-query shortcuts for the cloned HighwayEnv relabelling scene."""

from math import isfinite

import numpy as np
from highway_env.road.lane import StraightLane
from highway_env.road.road import LaneIndex, Road, RoadNetwork
from highway_env.utils import wrap_to_pi
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import ControlledVehicle, MDPVehicle
from highway_env.vehicle.kinematics import Vehicle

_SUPPORTED_VEHICLES = (Vehicle, ControlledVehicle, MDPVehicle, IDMVehicle)


class _RelabelLane(StraightLane):
    def local_coordinates(self, position: np.ndarray) -> tuple[float, float]:
        x = float(position[0]) - self._origin_x
        y = float(position[1]) - self._origin_y
        if not (isfinite(x) and isfinite(y)):
            return super().local_coordinates(position)
        return x, y


class _ParallelNetwork(RoadNetwork):
    def get_closest_lane_index(
        self, position: np.ndarray, heading: float | None = None
    ) -> LaneIndex:
        x, y = map(float, position)
        if not (isfinite(x) and isfinite(y) and (heading is None or isfinite(heading))):
            return super().get_closest_lane_index(position, heading)

        # Parallel lanes with the same endpoints share these penalties.
        s = x - self._start_x
        end = max(s - self._length, 0)
        start = max(0 - s, 0)
        angle = 0 if heading is None else abs(wrap_to_pi(heading))
        # Keep their original addition order even at exact distance ties.
        closest = min(self._lane_centers, key=lambda lane: abs(y - lane[1]) + end + start + angle)
        return closest[0]


class _RelabelRoad(Road):
    """Cache straight-lane neighbor queries and prune impossible collision pairs."""

    def act(self) -> None:
        # These vehicle types choose actions without moving. Share the lane
        # projections across all their IDM and MOBIL queries until Road.step().
        positions = np.stack([vehicle.position for vehicle in self.vehicles])
        if not np.isfinite(positions).all():
            super().act()
            return
        self._positions = positions
        try:
            super().act()
        finally:
            self._positions = None
            self._neighbors.clear()

    def _build_neighbors(self, lane_index: LaneIndex) -> tuple[np.ndarray, np.ndarray]:
        lane = self.network.get_lane(lane_index)
        longitudinal, lateral = (self._positions - lane.start).T
        eligible = (
            (np.abs(lateral) <= lane.width / 2 + 1)
            & (-lane.VEHICLE_LENGTH <= longitudinal)
            & (longitudinal < lane.length + lane.VEHICLE_LENGTH)
        )
        indices = np.arange(len(longitudinal))

        def select(signed_s: np.ndarray, *, inclusive: bool) -> np.ndarray:
            # Upstream keeps the last tied front vehicle and the first tied rear.
            order = np.lexsort((-indices if inclusive else indices, signed_s))
            if inclusive:
                ahead = signed_s[order] >= signed_s[:, None]
            else:
                ahead = signed_s[order] > signed_s[:, None]
            possible = ahead & eligible[order] & (order != indices[:, None])
            return np.where(possible.any(axis=1), order[possible.argmax(axis=1)], -1)

        return select(longitudinal, inclusive=True), select(-longitudinal, inclusive=False)

    def neighbour_vehicles(
        self, vehicle: Vehicle, lane_index: LaneIndex | None = None
    ) -> tuple[Vehicle | None, Vehicle | None]:
        lane_index = lane_index or vehicle.lane_index
        index = self._vehicle_indices.get(vehicle)
        if self._positions is None or lane_index is None or index is None:
            return super().neighbour_vehicles(vehicle, lane_index)
        if lane_index not in self._neighbors:
            self._neighbors[lane_index] = self._build_neighbors(lane_index)
        ahead, behind = self._neighbors[lane_index]
        front, rear = ahead[index], behind[index]
        return self.vehicles[front] if front >= 0 else None, self.vehicles[
            rear
        ] if rear >= 0 else None

    def step(self, dt: float) -> None:
        vehicles = self.vehicles
        for vehicle in vehicles:
            vehicle.step(dt)
        positions = np.stack([vehicle.position for vehicle in vehicles])
        speeds = np.asarray([vehicle.speed for vehicle in vehicles])
        i, j = self._pair_starts, self._pair_ends
        if np.isfinite(positions).all() and np.isfinite(speeds).all():
            # A pair can only pass HighwayEnv's sphere check if each axis
            # separation is within that radius. Keep rounding-boundary pairs.
            radii = self._pair_diagonals + speeds[i] * dt
            radii += np.maximum(1.0, np.abs(radii)) * 1e-12
            separation = np.abs(positions[i] - positions[j])
            candidates = np.flatnonzero((separation <= radii[:, None]).all(axis=1))
            i, j = i[candidates], j[candidates]

        # Preserve Road.step's pair order and run its original collision code.
        for first, second in zip(i, j, strict=True):
            vehicles[first].handle_collisions(vehicles[second], dt)


def optimize_relabel_road(road: Road) -> bool:
    """Enable the shortcuts only on geometry and vehicle types they cover."""
    if (
        type(road) is not Road
        or type(road.network) is not RoadNetwork
        or road.objects
        or road.neighbour_vehicles_connected_lanes
        or not all(type(vehicle) in _SUPPORTED_VEHICLES for vehicle in road.vehicles)
    ):
        return False
    all_lanes = [
        ((start, end, index), lane)
        for start, edges in road.network.graph.items()
        for end, lanes in edges.items()
        for index, lane in enumerate(lanes)
    ]
    if not all_lanes or any(
        type(lane) is not StraightLane
        or tuple(lane.direction) != (1, 0)
        or tuple(lane.direction_lateral) != (0, 1)
        for _, lane in all_lanes
    ):
        return False

    for _, lane in all_lanes:
        lane.__class__ = _RelabelLane
        lane._origin_x, lane._origin_y = map(float, lane.start)
    start_x, length = float(all_lanes[0][1].start[0]), float(all_lanes[0][1].length)
    if all(lane.start[0] == start_x and lane.length == length for _, lane in all_lanes):
        network = road.network
        network.__class__ = _ParallelNetwork
        network._start_x, network._length = start_x, length
        network._lane_centers = [(index, float(lane.start[1])) for index, lane in all_lanes]

    # Keep the original cloned Road object so all vehicle and RNG aliases survive.
    road.__class__ = _RelabelRoad
    road._positions = None
    road._neighbors = {}
    road._vehicle_indices = {vehicle: index for index, vehicle in enumerate(road.vehicles)}
    road._pair_starts, road._pair_ends = np.triu_indices(len(road.vehicles), k=1)
    diagonals = np.asarray([vehicle.diagonal for vehicle in road.vehicles])
    road._pair_diagonals = (diagonals[road._pair_starts] + diagonals[road._pair_ends]) / 2
    return True
