import io
import os
import threading
import zipfile
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from .schemas import RouteRequest

NODE_LIMIT = 25
DEADLINE_PENALTY = 100.0
CAPACITY_PENALTY = 100.0
CO2_PER_KM = 2.68
LOAD_WEIGHT = 0.5
ONLINE_EPISODES = 32
PPO_EPOCHS = 4
CLIP_EPSILON = 0.2
SERVICE_MINUTES = 5.0


class StopScorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features).squeeze(-1)


class OnlinePPOAgent:
    def __init__(self, checkpoint_path: Path, state_path: Path) -> None:
        torch.set_num_threads(1)
        self.checkpoint_path = checkpoint_path
        self.state_path = state_path
        self.scorer = StopScorer()
        self.critic = nn.Sequential(nn.Linear(5, 64), nn.Tanh(), nn.Linear(64, 1))
        self.optimizer = torch.optim.Adam(
            [*self.scorer.parameters(), *self.critic.parameters()], lr=3e-4
        )
        self._lock = threading.Lock()
        self.training_updates = 0
        if state_path.is_file():
            self._load_online_state()
        else:
            self._load_pretrained_actor()

    def _load_pretrained_actor(self) -> None:
        with zipfile.ZipFile(self.checkpoint_path) as archive:
            weights = torch.load(
                io.BytesIO(archive.read("policy.pth")),
                map_location="cpu",
                weights_only=True,
            )
        actor_weights = {
            key.removeprefix("action_net.scorer."): value
            for key, value in weights.items()
            if key.startswith("action_net.scorer.")
        }
        if not actor_weights:
            raise ValueError(
                f"The PPO checkpoint has no compatible per-stop actor: {self.checkpoint_path}"
            )
        self.scorer.load_state_dict(actor_weights, strict=True)

    def _load_online_state(self) -> None:
        saved = torch.load(self.state_path, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or set(saved) != {
            "scorer",
            "critic",
            "optimizer",
            "training_updates",
        }:
            raise ValueError(f"Invalid online PPO state file: {self.state_path}")
        self.scorer.load_state_dict(saved["scorer"], strict=True)
        self.critic.load_state_dict(saved["critic"], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.training_updates = int(saved["training_updates"])

    def optimize(
        self,
        route_request: RouteRequest,
        legs: Mapping[tuple[str, str], tuple[float, float]],
        lambda_weight: float,
    ) -> list[str]:
        with self._lock:
            self._train(route_request, legs, lambda_weight)
            self._save_online_state()
            return self._select_route(route_request, legs)

    def _features(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], tuple[float, float]],
        current_id: str,
        elapsed: float,
        visited: np.ndarray,
    ) -> np.ndarray:
        max_distance = max((distance for distance, _ in legs.values()), default=1.0) or 1.0
        max_time = max((duration for _, duration in legs.values()), default=1.0) or 1.0
        departure = _minutes(request.departure_time)
        rows = []
        for index, stop in enumerate(request.stops):
            distance, duration = legs[(current_id, stop.id)]
            deadline_slack = np.clip(
                (_minutes(stop.window_end) - departure - elapsed) / 1440.0, -1.0, 1.0
            )
            rows.append(
                [
                    duration / max_time,
                    distance / max_distance,
                    stop.load_kg / request.vehicle.capacity_kg,
                    deadline_slack,
                ]
            )
        features = np.zeros((NODE_LIMIT, 4), dtype=np.float32)
        features[: len(rows)] = np.asarray(rows, dtype=np.float32)
        return features

    def _rollout(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], tuple[float, float]],
        lambda_weight: float,
    ) -> tuple[list[dict[str, Tensor]], list[str], float]:
        visited = np.zeros(len(request.stops), dtype=bool)
        current_id = "__depot__"
        elapsed = 0.0
        remaining_load = sum(stop.load_kg for stop in request.stops)
        observations = []
        chosen_ids = []
        total_reward = 0.0

        while not visited.all():
            features = self._features(request, legs, current_id, elapsed, visited)
            mask = np.ones(NODE_LIMIT, dtype=bool)
            mask[: len(visited)] = visited
            candidate_count = int((~mask).sum())
            pooled = (
                features[: len(visited)][~visited].mean(axis=0)
                if candidate_count
                else np.zeros(4, dtype=np.float32)
            )
            state = np.append(pooled, candidate_count / NODE_LIMIT).astype(np.float32)
            feature_tensor = torch.from_numpy(features)
            mask_tensor = torch.from_numpy(mask)
            with torch.no_grad():
                logits = self.scorer(feature_tensor).masked_fill(mask_tensor, -1e9)
                distribution = Categorical(logits=logits)
                action = distribution.sample()
                old_log_probability = distribution.log_prob(action)
                value = self.critic(torch.from_numpy(state)).squeeze(-1)

            index = int(action.item())
            stop = request.stops[index]
            distance, duration = legs[(current_id, stop.id)]
            arrival = elapsed + duration
            start_wait = max(_minutes(stop.window_start) - _minutes(request.departure_time) - arrival, 0)
            elapsed = arrival + start_wait + SERVICE_MINUTES
            on_time = arrival + _minutes(request.departure_time) <= _minutes(stop.window_end)
            edge_co2 = CO2_PER_KM * distance * (
                1 + LOAD_WEIGHT * remaining_load / request.vehicle.capacity_kg
            )
            reward = -(edge_co2 + lambda_weight * (duration + start_wait + SERVICE_MINUTES))
            if not on_time:
                reward -= DEADLINE_PENALTY
            remaining_load -= stop.load_kg
            visited[index] = True
            current_id = stop.id
            chosen_ids.append(stop.id)
            observations.append(
                {
                    "features": feature_tensor,
                    "mask": mask_tensor,
                    "state": torch.from_numpy(state),
                    "action": action,
                    "old_log_probability": old_log_probability,
                    "value": value,
                    "reward": torch.tensor(reward, dtype=torch.float32),
                }
            )
            total_reward += reward

        distance, duration = legs[(current_id, "__depot__")]
        load_violation = remaining_load < -1e-6 or sum(
            stop.load_kg for stop in request.stops
        ) > request.vehicle.capacity_kg
        reward = -(CO2_PER_KM * distance + lambda_weight * duration)
        if load_violation:
            reward -= CAPACITY_PENALTY
        total_reward += reward
        observations[-1]["reward"] += torch.tensor(reward, dtype=torch.float32)
        return observations, chosen_ids, total_reward

    def _train(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], tuple[float, float]],
        lambda_weight: float,
    ) -> None:
        trajectories = [
            self._rollout(request, legs, lambda_weight)[0]
            for _ in range(ONLINE_EPISODES)
        ]
        batches = [transition for episode in trajectories for transition in episode]
        if not batches:
            return
        features = torch.stack([item["features"] for item in batches])
        masks = torch.stack([item["mask"] for item in batches])
        states = torch.stack([item["state"] for item in batches])
        actions = torch.stack([item["action"] for item in batches]).long()
        old_log_probabilities = torch.stack(
            [item["old_log_probability"] for item in batches]
        ).detach()

        advantages = []
        returns = []
        for episode in trajectories:
            episode_rewards = [item["reward"] for item in episode]
            episode_values = [item["value"].detach() for item in episode]
            next_advantage = torch.tensor(0.0)
            episode_advantages = []
            episode_returns = []
            for reward, value in zip(
                reversed(episode_rewards), reversed(episode_values), strict=True
            ):
                next_advantage = reward + 0.99 * next_advantage - value
                episode_advantages.append(next_advantage)
                episode_returns.append(next_advantage + value)
            advantages.extend(reversed(episode_advantages))
            returns.extend(reversed(episode_returns))
        advantage_tensor = torch.stack(advantages)
        advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (
            advantage_tensor.std(unbiased=False) + 1e-8
        )
        return_tensor = torch.stack(returns)

        self.scorer.train()
        self.critic.train()
        for _ in range(PPO_EPOCHS):
            logits = self.scorer(features).masked_fill(masks, -1e9)
            distribution = Categorical(logits=logits)
            log_probabilities = distribution.log_prob(actions)
            ratios = (log_probabilities - old_log_probabilities).exp()
            unclipped = ratios * advantage_tensor
            clipped = torch.clamp(
                ratios, 1 - CLIP_EPSILON, 1 + CLIP_EPSILON
            ) * advantage_tensor
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = nn.functional.mse_loss(
                self.critic(states).squeeze(-1), return_tensor
            )
            entropy_loss = distribution.entropy().mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy_loss
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                [*self.scorer.parameters(), *self.critic.parameters()], max_norm=0.5
            )
            self.optimizer.step()
        self.scorer.eval()
        self.critic.eval()
        self.training_updates += 1

    def _select_route(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], tuple[float, float]],
    ) -> list[str]:
        visited = np.zeros(len(request.stops), dtype=bool)
        current_id = "__depot__"
        elapsed = 0.0
        route = []
        self.scorer.eval()
        with torch.no_grad():
            while not visited.all():
                features = self._features(request, legs, current_id, elapsed, visited)
                mask = np.ones(NODE_LIMIT, dtype=bool)
                mask[: len(visited)] = visited
                logits = self.scorer(torch.from_numpy(features)).masked_fill(
                    torch.from_numpy(mask), -1e9
                )
                index = int(logits.argmax().item())
                stop = request.stops[index]
                duration = legs[(current_id, stop.id)][1]
                arrival = elapsed + duration
                elapsed = (
                    arrival
                    + max(
                        _minutes(stop.window_start)
                        - _minutes(request.departure_time)
                        - arrival,
                        0,
                    )
                    + SERVICE_MINUTES
                )
                visited[index] = True
                route.append(stop.id)
                current_id = stop.id
        return route

    def _save_online_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.state_path.with_suffix(".tmp")
        torch.save(
            {
                "scorer": self.scorer.state_dict(),
                "critic": self.critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "training_updates": self.training_updates,
            },
            temporary_path,
        )
        os.replace(temporary_path, self.state_path)


def _minutes(value: str) -> int:
    hours, minutes = (int(part) for part in value.split(":"))
    return hours * 60 + minutes


def make_agent(
    checkpoint_path: Path | None = None, state_path: Path | None = None
) -> OnlinePPOAgent:
    repository_root = Path(__file__).resolve().parents[2]
    backend_root = Path(__file__).resolve().parents[1]
    configured_checkpoint = os.getenv("ROUTE_MODEL_PATH", "").strip()
    checkpoint = checkpoint_path or Path(
        configured_checkpoint
        or repository_root / "TrainedModel" / "drl_scratch_lam2.0"
    ).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = (backend_root / checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Trained PPO checkpoint does not exist: {checkpoint}")
    online_state = state_path or Path(
        os.getenv(
            "ROUTE_AGENT_STATE_PATH",
            str(Path(__file__).resolve().parents[1] / ".agent_state" / "ppo_lambda2.pt"),
        )
    )
    if not online_state.is_absolute():
        online_state = (Path(__file__).resolve().parents[1] / online_state).resolve()
    return OnlinePPOAgent(checkpoint, online_state)
