import json
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ELEVATION_API_URL = "https://api.open-meteo.com/v1/elevation"
MAX_LOCATIONS_PER_REQUEST = 100
SAMPLE_SPACING_METERS = 500.0
REQUEST_TIMEOUT_SECONDS = 20

Coordinate = tuple[float, float]


class ElevationError(RuntimeError):
    pass


def sample_polyline(points: list[Coordinate]) -> list[Coordinate]:
    if not points:
        raise ElevationError("A road route must contain geometry points.")
    if len(points) == 1:
        return points

    sampled = [points[0]]
    next_sample_distance = SAMPLE_SPACING_METERS
    travelled_distance = 0.0
    for start, end in zip(points[:-1], points[1:], strict=True):
        segment_distance = _distance_meters(start, end)
        if segment_distance == 0:
            continue
        segment_end_distance = travelled_distance + segment_distance
        while next_sample_distance < segment_end_distance:
            fraction = (next_sample_distance - travelled_distance) / segment_distance
            sampled.append(
                (
                    start[0] + (end[0] - start[0]) * fraction,
                    start[1] + (end[1] - start[1]) * fraction,
                )
            )
            next_sample_distance += SAMPLE_SPACING_METERS
        travelled_distance = segment_end_distance
    if sampled[-1] != points[-1]:
        sampled.append(points[-1])
    return sampled


def fetch_elevations(points: list[Coordinate]) -> dict[Coordinate, float]:
    unique_points = list(dict.fromkeys(points))
    batches = [
        unique_points[index : index + MAX_LOCATIONS_PER_REQUEST]
        for index in range(0, len(unique_points), MAX_LOCATIONS_PER_REQUEST)
    ]
    if not batches:
        return {}

    with ThreadPoolExecutor(max_workers=4) as executor:
        elevations = list(executor.map(_fetch_elevation_batch, batches))

    result: dict[Coordinate, float] = {}
    for batch, values in zip(batches, elevations, strict=True):
        if len(values) != len(batch):
            raise ElevationError(
                "Open-Meteo returned an incomplete elevation profile."
            )
        result.update(zip(batch, values, strict=True))
    return result


def elevation_changes(
    points: list[Coordinate], elevations: dict[Coordinate, float]
) -> tuple[float, float]:
    values = [elevations[point] for point in points]
    ascent = 0.0
    descent = 0.0
    for previous, current in zip(values[:-1], values[1:], strict=True):
        difference = current - previous
        if abs(difference) <= 2.0:
            continue
        ascent += max(difference, 0.0)
        descent += max(-difference, 0.0)
    return ascent, descent


def _fetch_elevation_batch(points: list[Coordinate]) -> list[float]:
    query = urlencode(
        {
            "latitude": ",".join(f"{latitude:.6f}" for latitude, _ in points),
            "longitude": ",".join(f"{longitude:.6f}" for _, longitude in points),
        }
    )
    request = Request(
        f"{ELEVATION_API_URL}?{query}",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            body = response.read().decode("utf-8")
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise ElevationError(
            f"Open-Meteo Elevation API returned HTTP {error.code}: {detail}"
        ) from error
    except URLError as error:
        raise ElevationError(
            f"Open-Meteo Elevation API could not be reached: {error.reason}"
        ) from error

    try:
        parsed: Any = json.loads(body)
    except json.JSONDecodeError as error:
        raise ElevationError(
            "Open-Meteo Elevation API returned invalid JSON."
        ) from error
    if not isinstance(parsed, dict) or not isinstance(parsed.get("elevation"), list):
        raise ElevationError(
            "Open-Meteo Elevation API returned an invalid response."
        )
    values = parsed["elevation"]
    if len(values) != len(points):
        raise ElevationError(
            "Open-Meteo returned an incomplete elevation profile."
        )
    try:
        result = [float(value) for value in values]
    except (TypeError, ValueError) as error:
        raise ElevationError(
            "Open-Meteo returned a non-numeric elevation."
        ) from error
    if not all(math.isfinite(value) for value in result):
        raise ElevationError(
            "Open-Meteo returned a non-finite elevation."
        )
    return result


def _distance_meters(first: Coordinate, second: Coordinate) -> float:
    latitude1, longitude1 = map(math.radians, first)
    latitude2, longitude2 = map(math.radians, second)
    latitude_delta = latitude2 - latitude1
    longitude_delta = longitude2 - longitude1
    haversine = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(latitude1)
        * math.cos(latitude2)
        * math.sin(longitude_delta / 2) ** 2
    )
    return 6_371_000 * 2 * math.asin(math.sqrt(haversine))
