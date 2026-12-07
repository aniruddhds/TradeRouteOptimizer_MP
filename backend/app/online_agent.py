import io
import os
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from .emissions import CO2_PER_KM, LOAD_WEIGHT, estimate_leg_co2
from .schemas import RouteRequest
from .tomtom_routing import Leg

NODE_LIMIT = 25
DEADLINE_PENALTY = 100.0
CAPACITY_PENALTY = 100.0
ONLINE_EPISODES = 128
PPO_EPOCHS = 4
CLIP_EPSILON = 0.2
SERVICE_MINUTES = 5.0
EXACT_SEARCH_STOP_LIMIT = 10
BEAM_WIDTH = 512


@dataclass(frozen=True)
class _SearchState:
    order: tuple[str, ...]
    current_id: str
    elapsed: float
    remaining_load: float
    co2_kg: float
    objective: float
    remaining_indices: tuple[int, ...]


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
        legs: Mapping[tuple[str, str], Leg],
        lambda_weight: float,
        baseline_stop_ids: list[str],
    ) -> list[str] | None:
        with self._lock:
            candidates = self._train(route_request, legs, lambda_weight)
            self._save_online_state()
            if sum(stop.load_kg for stop in route_request.stops) > route_request.vehicle.capacity_kg:
                return None
            baseline_co2 = self._route_co2(
                route_request, legs, baseline_stop_ids
            )
            if len(route_request.stops) <= EXACT_SEARCH_STOP_LIMIT:
                return self._search_exact(
                    route_request,
                    legs,
                    lambda_weight,
                    baseline_co2,
                    [stop_ids for stop_ids, _ in candidates],
                )
            return self._search_beam(
                route_request,
                legs,
                lambda_weight,
                baseline_co2,
                [stop_ids for stop_ids, _ in candidates],
            )

    def _features(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], Leg],
        current_id: str,
        elapsed: float,
        visited: np.ndarray,
    ) -> np.ndarray:
        max_distance = max(
            (leg.distance_km for leg in legs.values()), default=1.0
        ) or 1.0
        max_time = max(
            (leg.duration_min for leg in legs.values()), default=1.0
        ) or 1.0
        departure = _minutes(request.departure_time)
        rows = []
        for index, stop in enumerate(request.stops):
            leg = legs[(current_id, stop.id)]
            distance, duration = leg.distance_km, leg.duration_min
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
        legs: Mapping[tuple[str, str], Leg],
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
            leg = legs[(current_id, stop.id)]
            duration = leg.duration_min
            arrival = elapsed + duration
            start_wait = max(_minutes(stop.window_start) - _minutes(request.departure_time) - arrival, 0)
            elapsed = arrival + start_wait + SERVICE_MINUTES
            on_time = arrival + _minutes(request.departure_time) <= _minutes(stop.window_end)
            edge_co2 = estimate_leg_co2(leg, request.vehicle, remaining_load)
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

        return_leg = legs[(current_id, "__depot__")]
        duration = return_leg.duration_min
        load_violation = remaining_load < -1e-6 or sum(
            stop.load_kg for stop in request.stops
        ) > request.vehicle.capacity_kg
        reward = -(
            estimate_leg_co2(return_leg, request.vehicle, 0.0)
            + lambda_weight * duration
        )
        if load_violation:
            reward -= CAPACITY_PENALTY
        total_reward += reward
        observations[-1]["reward"] += torch.tensor(reward, dtype=torch.float32)
        return observations, chosen_ids, total_reward

    def _train(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], Leg],
        lambda_weight: float,
    ) -> list[tuple[list[str], float]]:
        rollouts = [
            self._rollout(request, legs, lambda_weight)
            for _ in range(ONLINE_EPISODES)
        ]
        trajectories = [rollout[0] for rollout in rollouts]
        candidates = [(rollout[1], rollout[2]) for rollout in rollouts]
        batches = [transition for episode in trajectories for transition in episode]
        if not batches:
            return candidates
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
        return candidates

    def _route_co2(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], Leg],
        stop_ids: list[str],
    ) -> float:
        stops_by_id = {stop.id: stop for stop in request.stops}
        remaining_load = sum(stop.load_kg for stop in request.stops)
        current_id = "__depot__"
        total_co2 = 0.0
        for stop_id in stop_ids:
            stop = stops_by_id[stop_id]
            leg = legs[(current_id, stop_id)]
            total_co2 += estimate_leg_co2(
                leg, request.vehicle, remaining_load
            )
            remaining_load -= stop.load_kg
            current_id = stop_id
        return_leg = legs[(current_id, "__depot__")]
        return total_co2 + estimate_leg_co2(
            return_leg, request.vehicle, 0.0
        )

    def _route_cost_and_co2(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], Leg],
        stop_ids: list[str],
        lambda_weight: float,
    ) -> tuple[float, float] | None:
        if (
            len(stop_ids) != len(request.stops)
            or set(stop_ids) != {stop.id for stop in request.stops}
        ):
            return None
        if sum(stop.load_kg for stop in request.stops) > request.vehicle.capacity_kg:
            return None

        stops_by_id = {stop.id: stop for stop in request.stops}
        current_id = "__depot__"
        elapsed = 0.0
        departure = _minutes(request.departure_time)
        total_co2 = 0.0
        objective = 0.0
        remaining_load = sum(stop.load_kg for stop in request.stops)
        for stop_id in stop_ids:
            stop = stops_by_id[stop_id]
            leg = legs[(current_id, stop_id)]
            duration = leg.duration_min
            arrival = elapsed + duration
            if departure + arrival > _minutes(stop.window_end):
                return None
            waiting = max(
                _minutes(stop.window_start) - departure - arrival, 0
            )
            edge_co2 = estimate_leg_co2(leg, request.vehicle, remaining_load)
            total_co2 += edge_co2
            objective += edge_co2 + lambda_weight * (
                duration + waiting + SERVICE_MINUTES
            )
            elapsed = arrival + waiting + SERVICE_MINUTES
            remaining_load -= stop.load_kg
            current_id = stop_id
        return_leg = legs[(current_id, "__depot__")]
        total_co2 += estimate_leg_co2(return_leg, request.vehicle, 0.0)
        objective += (
            estimate_leg_co2(return_leg, request.vehicle, 0.0)
            + lambda_weight * return_leg.duration_min
        )
        return total_co2, objective

    def _search_exact(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], Leg],
        lambda_weight: float,
        baseline_co2: float,
        sampled_orders: list[list[str]] | None = None,
    ) -> list[str] | None:
        stops = request.stops
        departure = _minutes(request.departure_time)
        best_order: list[str] | None = None
        best_objective = float("inf")
        co2_limit = baseline_co2 - 1e-6
        for stop_ids in sampled_orders or []:
            result = self._route_cost_and_co2(
                request, legs, stop_ids, lambda_weight
            )
            if (
                result is not None
                and result[0] < co2_limit
                and result[1] < best_objective
            ):
                best_order = stop_ids
                best_objective = result[1]

        def visit(
            current_id: str,
            elapsed: float,
            remaining_indices: tuple[int, ...],
            remaining_load: float,
            co2_so_far: float,
            objective_so_far: float,
            order: list[str],
        ) -> None:
            nonlocal best_order, best_objective
            if co2_so_far >= co2_limit or objective_so_far >= best_objective:
                return
            co2_lower_bound = self._co2_lower_bound(
                request,
                legs,
                current_id,
                remaining_indices,
                remaining_load,
            )
            if co2_so_far + co2_lower_bound >= co2_limit:
                return
            minimum_travel_time = self._time_lower_bound(
                request,
                legs,
                current_id,
                remaining_indices,
            )
            objective_lower_bound = co2_lower_bound + (
                lambda_weight * minimum_travel_time
            )
            if objective_so_far + objective_lower_bound >= best_objective:
                return
            if not remaining_indices:
                return_leg = legs[(current_id, "__depot__")]
                duration = return_leg.duration_min
                return_co2 = estimate_leg_co2(
                    return_leg, request.vehicle, 0.0
                )
                total_co2 = co2_so_far + return_co2
                objective = (
                    objective_so_far
                    + return_co2
                    + lambda_weight * duration
                )
                if total_co2 < co2_limit and objective < best_objective:
                    best_order = list(order)
                    best_objective = objective
                return

            choices = sorted(
                remaining_indices,
                key=lambda index: (
                    legs[(current_id, stops[index].id)].distance_km,
                    legs[(current_id, stops[index].id)].duration_min,
                    _minutes(stops[index].window_end),
                ),
            )
            for index in choices:
                stop = stops[index]
                leg = legs[(current_id, stop.id)]
                duration = leg.duration_min
                arrival = elapsed + duration
                if departure + arrival > _minutes(stop.window_end):
                    continue
                waiting = max(
                    _minutes(stop.window_start) - departure - arrival, 0
                )
                edge_co2 = estimate_leg_co2(
                    leg, request.vehicle, remaining_load
                )
                if co2_so_far + edge_co2 >= co2_limit:
                    continue
                next_objective = objective_so_far + edge_co2 + lambda_weight * (
                    duration + waiting + SERVICE_MINUTES
                )
                if next_objective >= best_objective:
                    continue
                order.append(stop.id)
                visit(
                    stop.id,
                    arrival + waiting + SERVICE_MINUTES,
                    tuple(candidate for candidate in remaining_indices if candidate != index),
                    remaining_load - stop.load_kg,
                    co2_so_far + edge_co2,
                    next_objective,
                    order,
                )
                order.pop()

        visit(
            "__depot__",
            0.0,
            tuple(range(len(stops))),
            sum(stop.load_kg for stop in stops),
            0.0,
            0.0,
            [],
        )
        return best_order

    def _co2_lower_bound(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], Leg],
        current_id: str,
        remaining_indices: tuple[int, ...],
        remaining_load: float,
    ) -> float:
        if not remaining_indices:
            return 0.8 * CO2_PER_KM * legs[
                (current_id, "__depot__")
            ].distance_km

        remaining_stops = [request.stops[index] for index in remaining_indices]
        first_leg_distance = min(
            legs[(current_id, stop.id)].distance_km
            for stop in remaining_stops
        )
        return_leg_distance = min(
            legs[(stop.id, "__depot__")].distance_km
            for stop in remaining_stops
        )
        transition_distance = 0.0
        if len(remaining_stops) > 1:
            transition_distance = min(
                legs[(origin.id, destination.id)].distance_km
                for origin in remaining_stops
                for destination in remaining_stops
                if origin.id != destination.id
            )

        loads = sorted(
            (stop.load_kg for stop in remaining_stops), reverse=True
        )
        lower_bound = return_leg_distance
        for position in range(len(remaining_stops)):
            minimum_remaining_load = max(
                remaining_load - sum(loads[:position]), 0.0
            )
            minimum_distance = (
                first_leg_distance
                if position == 0
                else transition_distance
            )
            lower_bound += minimum_distance * (
                1
                + LOAD_WEIGHT
                * minimum_remaining_load
                / request.vehicle.capacity_kg
            )
        return 0.8 * CO2_PER_KM * lower_bound

    def _time_lower_bound(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], Leg],
        current_id: str,
        remaining_indices: tuple[int, ...],
    ) -> float:
        if not remaining_indices:
            return legs[(current_id, "__depot__")].duration_min
        remaining_stops = [request.stops[index] for index in remaining_indices]
        minimum_travel_time = min(
            legs[(current_id, stop.id)].duration_min
            for stop in remaining_stops
        )
        if len(remaining_stops) > 1:
            minimum_travel_time += (len(remaining_stops) - 1) * min(
                legs[(origin.id, destination.id)].duration_min
                for origin in remaining_stops
                for destination in remaining_stops
                if origin.id != destination.id
            )
        minimum_travel_time += min(
            legs[(stop.id, "__depot__")].duration_min
            for stop in remaining_stops
        )
        return minimum_travel_time + len(remaining_stops) * SERVICE_MINUTES

    def _search_beam(
        self,
        request: RouteRequest,
        legs: Mapping[tuple[str, str], Leg],
        lambda_weight: float,
        baseline_co2: float,
        sampled_orders: list[list[str]],
    ) -> list[str] | None:
        stops = request.stops
        departure = _minutes(request.departure_time)
        co2_limit = baseline_co2 - 1e-6
        best_order: list[str] | None = None
        best_objective = float("inf")

        for stop_ids in sampled_orders:
            result = self._route_cost_and_co2(
                request, legs, stop_ids, lambda_weight
            )
            if result is not None and result[0] < co2_limit and result[1] < best_objective:
                best_order = stop_ids
                best_objective = result[1]

        beam = [
            _SearchState(
                order=(),
                current_id="__depot__",
                elapsed=0.0,
                remaining_load=sum(stop.load_kg for stop in stops),
                co2_kg=0.0,
                objective=0.0,
                remaining_indices=tuple(range(len(stops))),
            )
        ]
        while beam:
            expanded = []
            for state in beam:
                for index in state.remaining_indices:
                    stop = stops[index]
                    leg = legs[(state.current_id, stop.id)]
                    duration = leg.duration_min
                    arrival = state.elapsed + duration
                    if departure + arrival > _minutes(stop.window_end):
                        continue
                    waiting = max(
                        _minutes(stop.window_start) - departure - arrival, 0
                    )
                    edge_co2 = estimate_leg_co2(
                        leg, request.vehicle, state.remaining_load
                    )
                    next_co2 = state.co2_kg + edge_co2
                    if next_co2 >= co2_limit:
                        continue
                    next_objective = state.objective + edge_co2 + lambda_weight * (
                        duration + waiting + SERVICE_MINUTES
                    )
                    if next_objective >= best_objective:
                        continue
                    next_order = (*state.order, stop.id)
                    next_indices = tuple(
                        candidate
                        for candidate in state.remaining_indices
                        if candidate != index
                    )
                    next_elapsed = arrival + waiting + SERVICE_MINUTES
                    next_load = state.remaining_load - stop.load_kg
                    if not next_indices:
                        return_leg = legs[(stop.id, "__depot__")]
                        total_co2 = next_co2 + estimate_leg_co2(
                            return_leg, request.vehicle, 0.0
                        )
                        objective = (
                            next_objective
                            + estimate_leg_co2(
                                return_leg, request.vehicle, 0.0
                            )
                            + lambda_weight * return_leg.duration_min
                        )
                        if total_co2 < co2_limit and objective < best_objective:
                            best_order = list(next_order)
                            best_objective = objective
                        continue
                    expanded.append(
                        _SearchState(
                            order=next_order,
                            current_id=stop.id,
                            elapsed=next_elapsed,
                            remaining_load=next_load,
                            co2_kg=next_co2,
                            objective=next_objective,
                            remaining_indices=next_indices,
                        )
                    )
            beam = self._prune_beam(expanded, len(stops))
        return best_order

    def _prune_beam(
        self, states: list[_SearchState], stop_count: int
    ) -> list[_SearchState]:
        if len(states) <= BEAM_WIDTH:
            return states
        per_start_limit = max(1, BEAM_WIDTH // stop_count)
        selected = []
        selected_ids = set()
        starts_count: dict[str, int] = {}
        for state in sorted(states, key=lambda candidate: candidate.objective):
            first_stop = state.order[0]
            count = starts_count.get(first_stop, 0)
            if count < per_start_limit:
                selected.append(state)
                selected_ids.add(id(state))
                starts_count[first_stop] = count + 1
            if len(selected) == BEAM_WIDTH:
                return selected
        if len(selected) < BEAM_WIDTH:
            for state in sorted(states, key=lambda candidate: candidate.objective):
                if id(state) not in selected_ids:
                    selected.append(state)
                    if len(selected) == BEAM_WIDTH:
                        break
        return selected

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
