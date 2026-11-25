from dataclasses import asdict, dataclass

import numpy as np

from route_optimizer.policies.scorer import RouteInputs

CO2_PER_KM = 2.68
LOAD_WEIGHT = 0.5


@dataclass(frozen=True)
class RouteMetrics:
    total_distance_km: float
    co2_kg: float
    travel_time_min: float
    on_time_pct: float
    capacity_violations: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def route_metrics(inputs: RouteInputs, order: list[int]) -> RouteMetrics:
    node_count = len(inputs.demand)
    if len(order) != node_count or set(order) != set(range(node_count)):
        raise ValueError("Route order must be a permutation of all route nodes.")

    remaining_load = float(inputs.demand.sum())
    elapsed = 0.0
    distance = 0.0
    travel_time = 0.0
    co2 = 0.0
    on_time_count = 0
    for current, following in zip(order, order[1:]):
        leg_distance = float(inputs.distances_km[current, following])
        leg_time = float(inputs.travel_times_min[current, following])
        distance += leg_distance
        travel_time += leg_time
        elapsed += leg_time
        co2 += CO2_PER_KM * leg_distance * (1 + LOAD_WEIGHT * remaining_load)
        remaining_load -= float(inputs.demand[following])
        on_time_count += int(elapsed <= inputs.deadlines_min[following])

    stop_count = max(node_count - 1, 1)
    capacity_violations = int(float(inputs.demand[1:].sum()) > 1.0 + 1e-9)
    return RouteMetrics(
        total_distance_km=distance,
        co2_kg=co2,
        travel_time_min=travel_time,
        on_time_pct=100 * on_time_count / stop_count,
        capacity_violations=capacity_violations,
    )
