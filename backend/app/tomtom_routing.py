import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request as UrlRequest
from urllib.request import urlopen

from .elevation import elevation_changes, fetch_elevations, sample_polyline
from .schemas import LatLng, RouteRequest, Stop

BASE_URL = "https://api.tomtom.com"
BATCH_SIZE = 100
BATCH_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class Leg:
    distance_km: float
    duration_min: float
    ascent_m: float = 0.0
    descent_m: float = 0.0
    geometry: list[tuple[float, float]] | None = None


@dataclass(frozen=True)
class CalculatedRoute:
    legs: list[Leg]
    geometry: list[tuple[float, float]]


class TomTomError(RuntimeError):
    pass


class TomTomRoutingClient:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = (
            api_key
            if api_key is not None
            else os.getenv("TOMTOM_API_KEY", "").strip()
        )

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def compute_matrix(
        self, route_request: RouteRequest
    ) -> dict[tuple[str, str], Leg]:
        stops = [_StopLocation("__depot__", route_request.depot.location)]
        stops.extend(
            _StopLocation(stop.id, stop.location) for stop in route_request.stops
        )
        departure = _departure_time(route_request.departure_time)
        pairs = [
            (origin, destination)
            for origin in stops
            for destination in stops
            if origin.id != destination.id
        ]
        result: dict[tuple[str, str], Leg] = {
            (stop.id, stop.id): Leg(0.0, 0.0)
            for stop in stops
        }
        route_profiles: dict[
            tuple[str, str], tuple[Leg, list[tuple[float, float]]]
        ] = {}

        for start in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[start : start + BATCH_SIZE]
            body = {
                "batchItems": [
                    {
                        "query": _route_query(
                            origin.location,
                            destination.location,
                            departure,
                            "polyline",
                        )
                    }
                    for origin, destination in batch
                ]
            }
            response = self._post_json(
                "/routing/1/batch/sync/json", body, BATCH_TIMEOUT_SECONDS
            )
            items = response.get("batchItems")
            if not isinstance(items, list) or len(items) != len(batch):
                raise TomTomError(
                    "TomTom Batch Routing returned an incomplete matrix response."
                )
            for (origin, destination), item in zip(batch, items, strict=True):
                status_code = item.get("statusCode")
                if status_code != 200:
                    detail = item.get("response", {})
                    message = (
                        detail.get("error", {}).get("description")
                        or detail.get("error", {}).get("message")
                        or str(detail)
                    )
                    raise TomTomError(
                        f"TomTom could not calculate a route between selected "
                        f"locations (HTTP {status_code}): {message}"
                    )
                route = _first_route(item.get("response", {}))
                summary = route.get("summary", {})
                geometry = _route_points(route)
                route_profiles[(origin.id, destination.id)] = (
                    Leg(
                        distance_km=float(summary["lengthInMeters"]) / 1000,
                        duration_min=float(summary["travelTimeInSeconds"]) / 60,
                        geometry=geometry,
                    ),
                    geometry,
                )
        self._attach_elevation(result, route_profiles)
        return result

    def compute_route(
        self, route_request: RouteRequest, ordered_stops: list[Stop]
    ) -> CalculatedRoute:
        locations = [
            route_request.depot.location,
            *(stop.location for stop in ordered_stops),
            route_request.depot.location,
        ]
        query = _route_query(
            locations[0],
            locations[-1],
            _departure_time(route_request.departure_time),
            "polyline",
            intermediate_locations=locations[1:-1],
        )
        response = self._get_json(f"/routing/1{query}")
        route = _first_route(response)
        route_legs = route.get("legs", [])
        if len(route_legs) != len(ordered_stops) + 1:
            raise TomTomError("TomTom Routing returned an incomplete route.")

        legs = []
        geometry: list[tuple[float, float]] = []
        route_profiles = {}
        for index, route_leg in enumerate(route_legs):
            summary = route_leg.get("summary", {})
            leg_key = (str(index), str(index + 1))
            leg_geometry = _route_points({"legs": [route_leg]})
            route_profiles[leg_key] = (
                Leg(
                    distance_km=float(summary["lengthInMeters"]) / 1000,
                    duration_min=float(summary["travelTimeInSeconds"]) / 60,
                    geometry=leg_geometry,
                ),
                leg_geometry,
            )
            for point in route_leg.get("points", []):
                coordinate = (
                    float(point["latitude"]),
                    float(point["longitude"]),
                )
                if not geometry or geometry[-1] != coordinate:
                    geometry.append(coordinate)
        if not geometry:
            raise TomTomError("TomTom Routing returned no route geometry.")
        profiled_legs: dict[tuple[str, str], Leg] = {}
        self._attach_elevation(profiled_legs, route_profiles)
        legs.extend(
            profiled_legs[(str(index), str(index + 1))]
            for index in range(len(route_legs))
        )
        return CalculatedRoute(legs, geometry)

    def _attach_elevation(
        self,
        result: dict[tuple[str, str], Leg],
        route_profiles: dict[
            tuple[str, str], tuple[Leg, list[tuple[float, float]]]
        ],
    ) -> None:
        sampled_profiles = {
            key: sample_polyline(points)
            for key, (_, points) in route_profiles.items()
        }
        elevation_points = list(
            dict.fromkeys(
                point
                for points in sampled_profiles.values()
                for point in points
            )
        )
        elevations = fetch_elevations(elevation_points)
        for key, (leg, _) in route_profiles.items():
            ascent, descent = elevation_changes(
                sampled_profiles[key], elevations
            )
            result[key] = Leg(
                distance_km=leg.distance_km,
                duration_min=leg.duration_min,
                ascent_m=ascent,
                descent_m=descent,
                geometry=leg.geometry,
            )

    def _post_json(
        self, endpoint: str, body: dict[str, Any], timeout: int
    ) -> dict[str, Any]:
        if not self.configured:
            raise TomTomError(
                "Live routing is not configured. Set TOMTOM_API_KEY in backend/.env."
            )
        url = f"{BASE_URL}{endpoint}?{urlencode({'key': self.api_key})}"
        request = UrlRequest(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._request_json(request, timeout)

    def _get_json(self, path: str) -> dict[str, Any]:
        if not self.configured:
            raise TomTomError(
                "Live routing is not configured. Set TOMTOM_API_KEY in backend/.env."
            )
        url = (
            f"{BASE_URL}{path}"
            f"{'&' if '?' in path else '?'}{urlencode({'key': self.api_key})}"
        )
        request = UrlRequest(url, headers={"Accept": "application/json"})
        return self._request_json(request, 60)

    def _request_json(
        self, request: UrlRequest, timeout: int
    ) -> dict[str, Any]:
        try:
            with urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            detail = detail.replace(self.api_key or "", "[redacted]")
            raise TomTomError(
                f"TomTom Routing API returned HTTP {error.code}: {detail}"
            ) from error
        except URLError as error:
            raise TomTomError(
                f"TomTom Routing API could not be reached: {error.reason}"
            ) from error
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as error:
            raise TomTomError("TomTom Routing API returned invalid JSON.") from error
        if not isinstance(parsed, dict):
            raise TomTomError("TomTom Routing API returned an invalid response.")
        return parsed


@dataclass(frozen=True)
class _StopLocation:
    id: str
    location: LatLng


def _route_query(
    origin: LatLng,
    destination: LatLng,
    departure: str,
    representation: str,
    *,
    intermediate_locations: list[LatLng] | None = None,
) -> str:
    points = [origin, *(intermediate_locations or []), destination]
    coordinates = ":".join(
        f"{point.lat:.7f},{point.lng:.7f}" for point in points
    )
    query = urlencode(
        {
            "traffic": "true",
            "departAt": departure,
            "travelMode": "car",
            "routeType": "fastest",
            "routeRepresentation": representation,
        }
    )
    return f"/calculateRoute/{coordinates}/json?{query}"


def _departure_time(departure_time: str) -> str:
    now = datetime.now().astimezone()
    hours, minutes = (int(value) for value in departure_time.split(":"))
    departure = now.replace(hour=hours, minute=minutes, second=0, microsecond=0)
    if departure < now:
        if (now - departure).total_seconds() > 60:
            raise TomTomError(
                "Departure time must be now or later today for live traffic routing."
            )
        return "now"
    return departure.isoformat(timespec="seconds")


def _first_route(response: dict[str, Any]) -> dict[str, Any]:
    routes = response.get("routes")
    if not isinstance(routes, list) or not routes:
        error = response.get("error", {})
        detail = error.get("description") or error.get("message")
        raise TomTomError(
            f"TomTom returned no route for the selected locations"
            f"{': ' + detail if detail else '.'}"
        )
    return routes[0]


def _route_points(route: dict[str, Any]) -> list[tuple[float, float]]:
    route_legs = route.get("legs")
    if not isinstance(route_legs, list) or not route_legs:
        raise TomTomError("TomTom Routing returned no road geometry for a leg.")
    points = []
    for route_leg in route_legs:
        leg_points = route_leg.get("points", [])
        if not isinstance(leg_points, list):
            raise TomTomError("TomTom Routing returned invalid road geometry.")
        for point in leg_points:
            points.append((float(point["latitude"]), float(point["longitude"])))
    if len(points) == 1:
        return [points[0], points[0]]
    if not points:
        raise TomTomError("TomTom Routing returned incomplete road geometry.")
    return points
