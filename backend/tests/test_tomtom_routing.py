from datetime import datetime
import io
import unittest
from unittest.mock import patch

from backend.app.schemas import LatLng, RouteRequest
from backend.app.tomtom_routing import (
    BATCH_SIZE,
    Leg,
    TomTomRoutingClient,
    _departure_time,
    _route_query,
)


def fake_elevations(points):
    return {point: point[0] * 1000 for point in points}


class TomTomRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        elevation_patcher = patch(
            "backend.app.tomtom_routing.fetch_elevations",
            side_effect=fake_elevations,
        )
        elevation_patcher.start()
        self.addCleanup(elevation_patcher.stop)
        self.departure = datetime.now().astimezone().strftime("%H:%M")
        self.request = RouteRequest.model_validate(
            {
                "depot": {
                    "name": "Depot",
                    "location": {"lat": 12.9, "lng": 77.6},
                },
                "stops": [
                    {
                        "id": "A",
                        "name": "A",
                        "location": {"lat": 12.91, "lng": 77.61},
                        "load_kg": 100,
                        "window_start": self.departure,
                        "window_end": "23:59",
                    },
                    {
                        "id": "B",
                        "name": "B",
                        "location": {"lat": 12.92, "lng": 77.62},
                        "load_kg": 100,
                        "window_start": self.departure,
                        "window_end": "23:59",
                    },
                ],
                "vehicle": {"type": "van", "capacity_kg": 800},
                "departure_time": self.departure,
                "lambda_weight": 2.0,
            }
        )

    def test_matrix_batches_live_traffic_route_requests(self) -> None:
        client = TomTomRoutingClient(api_key="test-key")
        batches = []

        def fake_post_json(endpoint, body, timeout):
            batches.append((endpoint, body, timeout))
            return {
                "batchItems": [
                    {
                        "statusCode": 200,
                        "response": {
                            "routes": [
                                {
                                    "summary": {
                                        "lengthInMeters": 1500,
                                        "travelTimeInSeconds": 120,
                                    },
                                    "legs": [
                                        {
                                            "points": [
                                                {"latitude": 12.9, "longitude": 77.6},
                                                {"latitude": 12.91, "longitude": 77.61},
                                            ]
                                        }
                                    ],
                                }
                            ]
                        },
                    }
                    for _ in body["batchItems"]
                ]
            }

        client._post_json = fake_post_json
        matrix = client.compute_matrix(self.request)

        self.assertEqual(len(batches), 1)
        endpoint, body, timeout = batches[0]
        self.assertEqual(endpoint, "/routing/1/batch/sync/json")
        self.assertLessEqual(len(body["batchItems"]), BATCH_SIZE)
        self.assertEqual(timeout, 60)
        self.assertIn("traffic=true", body["batchItems"][0]["query"])
        self.assertIn("routeRepresentation=polyline", body["batchItems"][0]["query"])
        self.assertEqual(
            (matrix[("__depot__", "A")].distance_km,
             matrix[("__depot__", "A")].duration_min),
            (1.5, 2.0),
        )
        self.assertGreater(matrix[("__depot__", "A")].ascent_m, 0)
        self.assertEqual(matrix[("A", "A")], Leg(0.0, 0.0))

    def test_route_request_uses_live_traffic_and_route_polyline(self) -> None:
        client = TomTomRoutingClient(api_key="test-key")
        requested = {}

        def fake_get_json(path):
            requested["path"] = path
            return {
                "routes": [
                    {
                        "legs": [
                            {
                                "summary": {
                                    "lengthInMeters": 1500,
                                    "travelTimeInSeconds": 120,
                                },
                                "points": [
                                    {"latitude": 12.9, "longitude": 77.6},
                                    {"latitude": 12.91, "longitude": 77.61},
                                ],
                            },
                            {
                                "summary": {
                                    "lengthInMeters": 2000,
                                    "travelTimeInSeconds": 180,
                                },
                                "points": [
                                    {"latitude": 12.91, "longitude": 77.61},
                                    {"latitude": 12.92, "longitude": 77.62},
                                ],
                            },
                            {
                                "summary": {
                                    "lengthInMeters": 2500,
                                    "travelTimeInSeconds": 240,
                                },
                                "points": [
                                    {"latitude": 12.92, "longitude": 77.62},
                                    {"latitude": 12.9, "longitude": 77.6},
                                ],
                            },
                        ]
                    }
                ]
            }

        client._get_json = fake_get_json
        route = client.compute_route(self.request, self.request.stops)

        self.assertIn("/routing/1/calculateRoute/", requested["path"])
        self.assertIn("traffic=true", requested["path"])
        self.assertIn("routeRepresentation=polyline", requested["path"])
        self.assertEqual(
            [(leg.distance_km, leg.duration_min) for leg in route.legs],
            [(1.5, 2), (2, 3), (2.5, 4)],
        )
        self.assertGreater(route.legs[0].ascent_m, 0)
        self.assertGreater(route.legs[2].descent_m, 0)
        self.assertEqual(len(route.geometry), 4)

    def test_matrix_limits_each_synchronous_batch_to_100_routes(self) -> None:
        request = self.request.model_copy(
            update={
                "stops": [
                    self.request.stops[0].model_copy(update={"id": f"S{i}"})
                    for i in range(10)
                ]
            }
        )
        client = TomTomRoutingClient(api_key="test-key")
        batch_sizes = []

        def fake_post_json(endpoint, body, timeout):
            batch_sizes.append(len(body["batchItems"]))
            return {
                "batchItems": [
                    {
                        "statusCode": 200,
                        "response": {
                            "routes": [
                                {
                                    "summary": {
                                        "lengthInMeters": 1000,
                                        "travelTimeInSeconds": 60,
                                    },
                                    "legs": [
                                        {
                                            "points": [
                                                {"latitude": 12.9, "longitude": 77.6},
                                                {"latitude": 12.91, "longitude": 77.61},
                                            ]
                                        }
                                    ],
                                }
                            ]
                        },
                    }
                    for _ in body["batchItems"]
                ]
            }

        client._post_json = fake_post_json
        matrix = client.compute_matrix(request)

        self.assertEqual(batch_sizes, [100, 10])
        self.assertEqual(len(matrix), 11 * 11)

    def test_route_queries_encode_traffic_and_locations(self) -> None:
        origin = LatLng(lat=12.9, lng=77.6)
        destination = LatLng(lat=12.91, lng=77.61)

        query = _route_query(origin, destination, "now", "summaryOnly")

        self.assertTrue(query.startswith("/calculateRoute/12.9000000,77.6000000:"))
        self.assertIn("traffic=true", query)
        self.assertIn("departAt=now", query)
        self.assertIn("routeRepresentation=summaryOnly", query)

    def test_departure_before_current_minute_uses_live_now(self) -> None:
        departure = datetime.now().astimezone().strftime("%H:%M")

        self.assertEqual(_departure_time(departure), "now")

    def test_batch_and_route_calls_share_the_configured_tomtom_key(self) -> None:
        client = TomTomRoutingClient(api_key="server-side-test-key")
        requests = []

        def fake_urlopen(request, timeout):
            requests.append((request, timeout))
            return io.BytesIO(b'{"routes":[{"legs":[]}]}')

        with patch("backend.app.tomtom_routing.urlopen", side_effect=fake_urlopen):
            client._post_json(
                "/routing/1/batch/sync/json", {"batchItems": []}, 60
            )
            client._get_json("/routing/1/calculateRoute/12,77:13,78/json")

        self.assertEqual(len(requests), 2)
        for request, _ in requests:
            self.assertIn("key=server-side-test-key", request.full_url)


if __name__ == "__main__":
    unittest.main()
