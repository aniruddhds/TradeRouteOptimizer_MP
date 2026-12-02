import unittest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.tomtom_routing import CalculatedRoute, Leg


REQUEST = {
    "depot": {"name": "Hub", "location": {"lat": 12.9352, "lng": 77.6245}},
    "stops": [
        {
            "id": "S1",
            "name": "Indiranagar",
            "location": {"lat": 12.9784, "lng": 77.6408},
            "load_kg": 120,
            "window_start": "09:00",
            "window_end": "11:30",
        },
        {
            "id": "S2",
            "name": "Whitefield",
            "location": {"lat": 12.9698, "lng": 77.75},
            "load_kg": 200,
            "window_start": "10:00",
            "window_end": "13:00",
        },
    ],
    "vehicle": {"type": "van", "capacity_kg": 800},
    "departure_time": "09:00",
    "lambda_weight": 2.0,
}


class FakeAgent:
    training_updates = 3

    def optimize(self, route_request, legs, lambda_weight, baseline_stop_ids):
        self.lambda_weight = lambda_weight
        self.baseline_stop_ids = baseline_stop_ids
        return [stop.id for stop in reversed(route_request.stops)]


class FakeTomTomRouting:
    configured = True

    def __init__(self, mode="green"):
        self.mode = mode

    def compute_matrix(self, route_request):
        ids = ["__depot__", *(stop.id for stop in route_request.stops)]
        return {
            (origin, destination): Leg(1.0, 5.0)
            for origin in ids
            for destination in ids
        }

    def compute_route(self, route_request, ordered_stops):
        if self.mode == "same":
            distance = 2.0 if ordered_stops[0].id == "S1" else 2.1
            duration = 5.0
        elif self.mode == "late" and ordered_stops[0].id == "S2":
            distance, duration = 0.1, 100.0
        else:
            distance = 2.0 if ordered_stops[0].id == "S1" else 1.0
            duration = 5.0
        return CalculatedRoute(
            legs=[
                Leg(distance, duration)
                for _ in range(len(ordered_stops) + 1)
            ],
            geometry=[(12.9, 77.6), (13.0, 77.7)],
        )


class RouteApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.client.__enter__()
        app.state.optimizer = None
        app.state.model_checkpoint = None
        app.state.routing_client = None

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)

    def test_health_matches_frontend_contract_without_model(self) -> None:
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "model_loaded": False,
                "model_checkpoint": None,
                "live_routing_available": False,
            },
        )

    def test_compare_requires_tomtom_configuration(self) -> None:
        app.state.optimizer = object()
        response = self.client.post("/api/routes/compare", json=REQUEST)

        self.assertEqual(response.status_code, 503)
        self.assertIn("TOMTOM_API_KEY", response.json()["detail"])

    def test_compare_uses_selected_stops_and_reward_weight(self) -> None:
        agent = FakeAgent()
        app.state.optimizer = agent
        app.state.routing_client = FakeTomTomRouting()

        response = self.client.post("/api/routes/compare", json=REQUEST)

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["mode"], "trained")
        self.assertEqual(
            [item["stop_id"] for item in body["optimized"]["sequence"]],
            ["S2", "S1"],
        )
        self.assertEqual(
            [item["stop_id"] for item in body["baseline"]["sequence"]],
            ["S1", "S2"],
        )
        self.assertEqual(agent.baseline_stop_ids, ["S1", "S2"])
        self.assertEqual(body["lambda_weight"], 2.0)
        self.assertEqual(body["agent_training_updates"], 3)
        self.assertEqual(body["emission_assumptions"]["kg_co2_per_km"], 2.68)
        self.assertEqual(agent.lambda_weight, 2.0)

    def test_compare_hides_alternative_without_strict_co2_improvement(self) -> None:
        app.state.optimizer = FakeAgent()
        app.state.routing_client = FakeTomTomRouting(mode="same")

        response = self.client.post("/api/routes/compare", json=REQUEST)

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIsNone(body["optimized"])
        self.assertIn("Only the traditional route is shown", body["model_status"])

    def test_compare_rejects_lower_co2_candidate_that_misses_a_window(self) -> None:
        app.state.optimizer = FakeAgent()
        app.state.routing_client = FakeTomTomRouting(mode="late")

        response = self.client.post("/api/routes/compare", json=REQUEST)

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIsNone(body["optimized"])
        self.assertIn("all-deliveries-on-time", body["model_status"])

    def test_compare_rejects_candidate_over_vehicle_capacity(self) -> None:
        app.state.optimizer = FakeAgent()
        app.state.routing_client = FakeTomTomRouting()
        overloaded_request = {
            **REQUEST,
            "vehicle": {"type": "van", "capacity_kg": 100},
        }

        response = self.client.post("/api/routes/compare", json=overloaded_request)

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["optimized"])

    def test_compare_rejects_invalid_coordinates(self) -> None:
        invalid_request = {**REQUEST, "depot": {"name": "Hub", "location": {"lat": 120, "lng": 0}}}

        response = self.client.post("/api/routes/compare", json=invalid_request)

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
