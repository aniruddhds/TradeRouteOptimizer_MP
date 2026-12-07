from dataclasses import dataclass
from itertools import permutations
from time import perf_counter
from typing import Mapping

from .emissions import estimate_leg_co2
from .online_agent import SERVICE_MINUTES
from .schemas import RouteOption, RouteRequest, RouteResult, Stop
from .tomtom_routing import CalculatedRoute, Leg

MAX_EXHAUSTIVE_ROUTE_STOPS = 6


@dataclass(frozen=True)
class _ScoredRouteOption:
    stop_ids: tuple[str, ...]
    result: RouteResult
    objective_score: float
    feasible: bool
    improves_co2: bool
    failure_reasons: tuple[str, ...]


def _minutes(time_text: str) -> int:
    hours, minutes = (int(part) for part in time_text.split(":"))
    return hours * 60 + minutes


def traditional_stop_order(
    request: RouteRequest, legs: Mapping[tuple[str, str], Leg]
) -> list[Stop]:
    remaining = list(request.stops)
    ordered = []
    current_id = "__depot__"
    elapsed = 0.0
    departure = _minutes(request.departure_time)

    while remaining:
        def priority(stop: Stop) -> tuple[bool, float, float, int, str]:
            leg = legs[(current_id, stop.id)]
            arrival = departure + elapsed + leg.duration_min
            can_meet_window = arrival <= _minutes(stop.window_end)
            return (
                not can_meet_window,
                leg.distance_km,
                leg.duration_min,
                _minutes(stop.window_end),
                stop.id,
            )

        stop = min(remaining, key=priority)
        leg = legs[(current_id, stop.id)]
        arrival = elapsed + leg.duration_min
        elapsed = (
            arrival
            + max(_minutes(stop.window_start) - departure - arrival, 0)
            + SERVICE_MINUTES
        )
        ordered.append(stop)
        remaining.remove(stop)
        current_id = stop.id

    return ordered


def _format_minutes(value: float) -> str:
    total_minutes = round(value) % (24 * 60)
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def _join_leg_geometry(legs: list[Leg]) -> list[tuple[float, float]]:
    geometry: list[tuple[float, float]] = []
    for leg in legs:
        for point in leg.geometry or []:
            if not geometry or geometry[-1] != point:
                geometry.append(point)
    return geometry


def evaluate_route(
    label: str,
    stops: list[Stop],
    request: RouteRequest,
    route: CalculatedRoute,
) -> RouteResult:
    started = perf_counter()
    if len(route.legs) != len(stops) + 1:
        raise ValueError("A calculated route must include each stop and the return leg.")

    start_minute = _minutes(request.departure_time)
    clock = float(start_minute)
    remaining_load = sum(stop.load_kg for stop in stops)
    on_time_count = 0
    distance_km = 0.0
    co2_kg = 0.0
    sequence = []

    for stop, leg in zip(stops, route.legs[:-1], strict=True):
        distance_km += leg.distance_km
        co2_kg += estimate_leg_co2(leg, request.vehicle, remaining_load)
        clock += leg.duration_min
        on_time = clock <= _minutes(stop.window_end)
        on_time_count += int(on_time)
        sequence.append(
            {
                "stop_id": stop.id,
                "name": stop.name,
                "arrival_time": _format_minutes(clock),
                "on_time": on_time,
            }
        )
        clock += max(_minutes(stop.window_start) - clock, 0) + SERVICE_MINUTES
        remaining_load -= stop.load_kg

    return_leg = route.legs[-1]
    distance_km += return_leg.distance_km
    co2_kg += estimate_leg_co2(return_leg, request.vehicle, 0.0)
    clock += return_leg.duration_min
    capacity_violations = int(
        sum(stop.load_kg for stop in stops) > request.vehicle.capacity_kg
    )

    return RouteResult(
        label=label,
        sequence=sequence,
        geometry=route.geometry,
        total_distance_km=round(distance_km, 2),
        total_time_min=round(clock - start_minute, 1),
        co2_kg=round(co2_kg, 2),
        on_time_rate=round(on_time_count / len(stops), 3) if stops else 0,
        capacity_violations=capacity_violations,
        runtime_ms=round((perf_counter() - started) * 1000, 2),
    )


def enumerate_route_options(
    request: RouteRequest,
    legs: Mapping[tuple[str, str], Leg],
    baseline_co2: float,
    lambda_weight: float,
) -> list[RouteOption]:
    if len(request.stops) > MAX_EXHAUSTIVE_ROUTE_STOPS:
        return []

    total_load = sum(stop.load_kg for stop in request.stops)
    scored_options: list[_ScoredRouteOption] = []
    for order in permutations(request.stops):
        stop_order = list(order)
        path = ["__depot__", *(stop.id for stop in stop_order), "__depot__"]
        route_legs = [
            legs[(origin, destination)]
            for origin, destination in zip(path[:-1], path[1:], strict=True)
        ]
        route = CalculatedRoute(
            legs=route_legs,
            geometry=_join_leg_geometry(route_legs),
        )
        result = evaluate_route(
            "Route option", stop_order, request, route
        )
        failure_reasons = []
        late_stops = [
            stop.name for stop in result.sequence if not stop.on_time
        ]
        if late_stops:
            failure_reasons.append(
                f"Misses time windows: {', '.join(late_stops)}."
            )
        if result.capacity_violations:
            failure_reasons.append(
                f"Total delivery load ({total_load:g} kg) exceeds vehicle "
                f"capacity ({request.vehicle.capacity_kg:g} kg)."
            )
        scored_options.append(
            _ScoredRouteOption(
                stop_ids=tuple(stop.id for stop in stop_order),
                result=result,
                objective_score=round(
                    result.co2_kg + lambda_weight * result.total_time_min, 2
                ),
                feasible=not failure_reasons,
                improves_co2=result.co2_kg < baseline_co2,
                failure_reasons=tuple(failure_reasons),
            )
        )

    def balanced_key(option: _ScoredRouteOption) -> tuple:
        return (
            option.objective_score,
            option.result.co2_kg,
            option.result.total_time_min,
            option.stop_ids,
        )

    feasible_options = [
        option for option in scored_options if option.feasible
    ]
    best_balanced = (
        min(feasible_options, key=balanced_key) if feasible_options else None
    )
    lowest_co2 = (
        min(
            feasible_options,
            key=lambda option: (
                option.result.co2_kg,
                option.objective_score,
                option.stop_ids,
            ),
        )
        if feasible_options
        else None
    )
    scored_options.sort(
        key=lambda option: (
            not option.feasible,
            *balanced_key(option),
        )
    )

    return [
        RouteOption(
            rank=rank,
            sequence=option.result.sequence,
            geometry=option.result.geometry,
            total_distance_km=option.result.total_distance_km,
            total_time_min=option.result.total_time_min,
            co2_kg=option.result.co2_kg,
            objective_score=option.objective_score,
            feasible=option.feasible,
            improves_co2=option.improves_co2,
            is_best_balanced=option is best_balanced,
            is_lowest_co2=option is lowest_co2,
            failure_reasons=list(option.failure_reasons),
        )
        for rank, option in enumerate(scored_options, start=1)
    ]
