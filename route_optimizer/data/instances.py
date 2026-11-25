import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from route_optimizer.policies.scorer import RouteInputs


@dataclass(frozen=True)
class DatasetInstance:
    id: str
    family: str
    distances_km: np.ndarray
    base_travel_times_min: np.ndarray
    demand: np.ndarray
    capacity: float
    deadlines_min: np.ndarray
    hour: int

    def route_inputs(self, traffic_multipliers: dict[str, float]) -> RouteInputs:
        multiplier = traffic_multipliers.get(str(self.hour), 1.0)
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(f"Traffic multiplier for route hour {self.hour} must be positive.")
        demand_fraction = self.demand / self.capacity
        demand_fraction[0] = 0.0
        return RouteInputs(
            distances_km=self.distances_km,
            travel_times_min=self.base_travel_times_min * multiplier,
            demand=demand_fraction,
            deadlines_min=self.deadlines_min,
        )


class DatasetStore:
    def __init__(self, instances: dict[str, dict[str, DatasetInstance]]) -> None:
        self._instances = instances

    def instances_for(self, family: str) -> dict[str, DatasetInstance]:
        return dict(self._instances.get(family, {}))


def load_dataset_store(paths: dict[str, Path]) -> DatasetStore:
    instances: dict[str, dict[str, DatasetInstance]] = {}
    for family in ("amazon", "lpg"):
        path = paths.get(f"{family}_instances")
        if path is None:
            raise ValueError(f"Configuration is missing the {family}_instances path.")
        if not path.is_file():
            raise FileNotFoundError(f"Configured {family} route instances do not exist: {path}")
        with path.open("rb") as file:
            raw_instances = pickle.load(file)
        if not isinstance(raw_instances, list):
            raise ValueError(f"Configured {family} instances file must contain a list.")
        family_instances = {}
        for raw in raw_instances:
            instance = _parse_instance(family, raw)
            if instance.id in family_instances:
                raise ValueError(f"Duplicate {family} dataset route ID: {instance.id}")
            family_instances[instance.id] = instance
        instances[family] = family_instances
    return DatasetStore(instances)


def _parse_instance(family: str, raw: object) -> DatasetInstance:
    required = {"id", "dist", "time", "demand", "deadline", "capacity", "hour"}
    if not isinstance(raw, dict) or not required.issubset(raw):
        raise ValueError(f"Invalid record in {family} dataset instances.")

    route_id = raw["id"]
    if not isinstance(route_id, str) or not route_id:
        raise ValueError(f"Invalid route ID in {family} dataset instances.")
    distances = np.asarray(raw["dist"], dtype=np.float64)
    travel_times = np.asarray(raw["time"], dtype=np.float64)
    demand = np.asarray(raw["demand"], dtype=np.float64)
    deadlines = np.asarray(raw["deadline"], dtype=np.float64)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError(f"Route {route_id} distance matrix must be square.")
    count = distances.shape[0]
    if (
        travel_times.shape != (count, count)
        or demand.shape != (count,)
        or deadlines.shape != (count,)
    ):
        raise ValueError(f"Route {route_id} arrays have incompatible dimensions.")
    if not all(
        np.isfinite(array).all()
        for array in (distances, travel_times, demand, deadlines)
    ):
        raise ValueError(f"Route {route_id} contains non-finite dataset values.")

    capacity = float(raw["capacity"])
    hour = int(raw["hour"])
    if not np.isfinite(capacity) or capacity <= 0 or not 0 <= hour <= 23:
        raise ValueError(f"Route {route_id} has invalid capacity or departure hour.")
    return DatasetInstance(
        id=route_id,
        family=family,
        distances_km=distances,
        base_travel_times_min=travel_times,
        demand=demand,
        capacity=capacity,
        deadlines_min=deadlines,
        hour=hour,
    )
