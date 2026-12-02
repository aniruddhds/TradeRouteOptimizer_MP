from time import perf_counter
from typing import Mapping

from .online_agent import CO2_PER_KM, LOAD_WEIGHT, SERVICE_MINUTES
from .schemas import RouteRequest, RouteResult, Stop
from .tomtom_routing import CalculatedRoute, Leg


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
        co2_kg += (
            CO2_PER_KM
            * leg.distance_km
            * (1 + LOAD_WEIGHT * remaining_load / request.vehicle.capacity_kg)
        )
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
    co2_kg += CO2_PER_KM * return_leg.distance_km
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
