import tempfile
import unittest
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import torch

from backend.app.online_agent import OnlinePPOAgent, make_agent
from backend.app.schemas import RouteRequest
from backend.app.tomtom_routing import Leg


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "TrainedModel" / "drl_scratch_lam2.0"


REQUEST = RouteRequest.model_validate(
    {
        "depot": {"name": "Depot", "location": {"lat": 12.9, "lng": 77.6}},
        "stops": [
            {
                "id": "A",
                "name": "A",
                "location": {"lat": 12.91, "lng": 77.61},
                "load_kg": 100,
                "window_start": "09:00",
                "window_end": "11:00",
            },
            {
                "id": "B",
                "name": "B",
                "location": {"lat": 12.92, "lng": 77.62},
                "load_kg": 100,
                "window_start": "09:00",
                "window_end": "12:00",
            },
        ],
        "vehicle": {"type": "van", "capacity_kg": 800},
        "departure_time": "09:00",
        "lambda_weight": 2.0,
    }
)


class OnlinePPOAgentTests(unittest.TestCase):
    def test_configured_checkpoint_path_is_relative_to_backend_env(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(
                "os.environ",
                {"ROUTE_MODEL_PATH": r"..\TrainedModel\drl_scratch_lam2.0"},
            ):
                agent = make_agent(state_path=Path(directory) / "agent.pt")

        self.assertEqual(agent.checkpoint_path, CHECKPOINT.resolve())

    def test_checkpoint_warm_starts_agent_and_updates_persist(self) -> None:
        legs = {
            (origin, destination): Leg(distance, duration)
            for origin, destination, distance, duration in [
                ("__depot__", "__depot__", 0, 0),
                ("__depot__", "A", 2, 5),
                ("__depot__", "B", 3, 7),
                ("A", "__depot__", 2, 5),
                ("A", "A", 0, 0),
                ("A", "B", 1, 3),
                ("B", "__depot__", 3, 7),
                ("B", "A", 1, 3),
                ("B", "B", 0, 0),
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "agent.pt"
            agent = OnlinePPOAgent(CHECKPOINT, state_path)

            torch.manual_seed(7)
            reward_with_time_weight = agent._rollout(REQUEST, legs, 2.0)[2]
            torch.manual_seed(7)
            reward_without_time_weight = agent._rollout(REQUEST, legs, 0.0)[2]
            self.assertLess(reward_with_time_weight, reward_without_time_weight)

            order = agent.optimize(
                REQUEST,
                legs,
                lambda_weight=2.0,
                baseline_stop_ids=["B", "A"],
            )

            self.assertTrue(order is None or set(order) == {"A", "B"})
            self.assertEqual(agent.training_updates, 1)
            self.assertTrue(state_path.is_file())
            restored = OnlinePPOAgent(CHECKPOINT, state_path)
            self.assertEqual(restored.training_updates, 1)

    def test_exact_search_selects_lower_emission_route(self) -> None:
        legs = {
            (origin, destination): Leg(distance, duration)
            for origin, destination, distance, duration in [
                ("__depot__", "__depot__", 0, 0),
                ("__depot__", "A", 2, 5),
                ("__depot__", "B", 3, 7),
                ("A", "__depot__", 2, 5),
                ("A", "A", 0, 0),
                ("A", "B", 1, 3),
                ("B", "__depot__", 3, 7),
                ("B", "A", 1, 3),
                ("B", "B", 0, 0),
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            agent = OnlinePPOAgent(CHECKPOINT, Path(directory) / "agent.pt")
            with (
                patch.object(
                    agent,
                    "_train",
                    return_value=[(["A", "B"], -10.0), (["B", "A"], -1.0)],
                ),
                patch.object(agent, "_save_online_state"),
            ):
                order = agent.optimize(
                    REQUEST,
                    legs,
                    lambda_weight=2.0,
                    baseline_stop_ids=["B", "A"],
                )

        self.assertEqual(order, ["A", "B"])

    def test_exact_search_avoids_steep_leg_when_selecting_stop_order(self) -> None:
        ids = ["__depot__", "A", "B"]
        legs = {
            (origin, destination): Leg(
                1.0,
                1.0,
                ascent_m=3000.0 if (origin, destination) == ("__depot__", "A") else 0.0,
            )
            for origin in ids
            for destination in ids
        }

        with tempfile.TemporaryDirectory() as directory:
            agent = OnlinePPOAgent(CHECKPOINT, Path(directory) / "agent.pt")
            baseline_co2 = agent._route_co2(REQUEST, legs, ["A", "B"])
            order = agent._search_exact(
                REQUEST,
                legs,
                lambda_weight=0.0,
                baseline_co2=baseline_co2,
            )

        self.assertEqual(order, ["B", "A"])

    def test_exact_search_matches_best_feasible_permutation(self) -> None:
        request_data = REQUEST.model_dump()
        request_data["stops"].append(
            {
                "id": "C",
                "name": "C",
                "location": {"lat": 12.93, "lng": 77.63},
                "load_kg": 150,
                "window_start": "09:15",
                "window_end": "11:30",
            }
        )
        request = RouteRequest.model_validate(request_data)
        ids = ["__depot__", "A", "B", "C"]
        legs = {
            (origin, destination): Leg(
                0.0 if origin == destination else float(
                    (ids.index(origin) * 3 + ids.index(destination) * 5) % 7 + 1
                ),
                0.0 if origin == destination else float(
                    (ids.index(origin) + ids.index(destination)) % 4 + 2
                ),
            )
            for origin in ids
            for destination in ids
        }
        baseline_order = ["A", "B", "C"]

        with tempfile.TemporaryDirectory() as directory:
            agent = OnlinePPOAgent(CHECKPOINT, Path(directory) / "agent.pt")
            baseline_co2 = agent._route_co2(request, legs, baseline_order)
            feasible = [
                (order, agent._route_cost_and_co2(request, legs, list(order), 2.0))
                for order in permutations(("A", "B", "C"))
            ]
            expected = [
                result[1]
                for order, result in feasible
                if result is not None
                and result[0] < baseline_co2 - 1e-6
            ]
            selected = agent._search_exact(
                request, legs, lambda_weight=2.0, baseline_co2=baseline_co2
            )
            self.assertTrue(expected)
            self.assertIsNotNone(selected)
            self.assertIsNotNone(
                agent._route_cost_and_co2(request, legs, selected, 2.0)
            )
            selected_result = agent._route_cost_and_co2(
                request, legs, selected, 2.0
            )

        self.assertAlmostEqual(selected_result[1], min(expected))

    def test_returns_no_route_when_no_order_beats_baseline(self) -> None:
        ids = ["__depot__", "A", "B"]
        legs = {
            (origin, destination): Leg(
                0.0 if origin == destination else 1.0,
                0.0 if origin == destination else 5.0,
            )
            for origin in ids
            for destination in ids
        }
        with tempfile.TemporaryDirectory() as directory:
            agent = OnlinePPOAgent(CHECKPOINT, Path(directory) / "agent.pt")
            with (
                patch.object(agent, "_train", return_value=[(["B", "A"], -1.0)]),
                patch.object(agent, "_save_online_state"),
            ):
                order = agent.optimize(
                    REQUEST,
                    legs,
                    lambda_weight=2.0,
                    baseline_stop_ids=["B", "A"],
                )

        self.assertIsNone(order)

    def test_beam_search_finds_feasible_lower_emission_route_over_ten_stops(self) -> None:
        stops = [
            {
                "id": f"S{index}",
                "name": f"Stop {index}",
                "location": {"lat": 12.9, "lng": 77.6},
                "load_kg": 1,
                "window_start": "09:00",
                "window_end": "23:59",
            }
            for index in range(11)
        ]
        request = RouteRequest.model_validate(
            {
                "depot": {
                    "name": "Depot",
                    "location": {"lat": 12.9, "lng": 77.6},
                },
                "stops": stops,
                "vehicle": {"type": "van", "capacity_kg": 100},
                "departure_time": "09:00",
                "lambda_weight": 2.0,
            }
        )
        baseline_order = [stop["id"] for stop in stops]
        path = ["__depot__", *baseline_order, "__depot__"]
        baseline_edges = set(zip(path[:-1], path[1:], strict=True))
        ids = ["__depot__", *baseline_order]
        legs = {
            (origin, destination): Leg(
                0.0
                if origin == destination
                else 10.0
                if (origin, destination) in baseline_edges
                else 1.0,
                0.0 if origin == destination else 1.0,
            )
            for origin in ids
            for destination in ids
        }

        with tempfile.TemporaryDirectory() as directory:
            agent = OnlinePPOAgent(CHECKPOINT, Path(directory) / "agent.pt")
            baseline_co2 = agent._route_co2(request, legs, baseline_order)
            order = agent._search_beam(
                request,
                legs,
                lambda_weight=2.0,
                baseline_co2=baseline_co2,
                sampled_orders=[],
            )

        self.assertIsNotNone(order)
        assert order is not None
        self.assertLess(agent._route_co2(request, legs, order), baseline_co2)
        self.assertIsNotNone(agent._route_cost_and_co2(request, legs, order, 2.0))


if __name__ == "__main__":
    unittest.main()
