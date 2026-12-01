import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from backend.app.online_agent import OnlinePPOAgent, make_agent
from backend.app.schemas import RouteRequest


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
            (origin, destination): (distance, duration)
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

            order = agent.optimize(REQUEST, legs, lambda_weight=2.0)

            self.assertEqual(set(order), {"A", "B"})
            self.assertEqual(agent.training_updates, 1)
            self.assertTrue(state_path.is_file())
            restored = OnlinePPOAgent(CHECKPOINT, state_path)
            self.assertEqual(restored.training_updates, 1)


if __name__ == "__main__":
    unittest.main()
