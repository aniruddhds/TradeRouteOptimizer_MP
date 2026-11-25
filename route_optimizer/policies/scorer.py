from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy

FEATURE_NAMES = (
    "travel_time_from_here",
    "distance_from_here",
    "demand_fraction",
    "deadline_slack",
)
DEFAULT_NODE_COUNT = 15

if TYPE_CHECKING:
    from backend.app.dataset_store import DatasetInstance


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

    def forward(self, features: Tensor, visited: Tensor) -> Tensor:
        logits = self.net(features).squeeze(-1)
        return logits.masked_fill(visited, -1e9)


@dataclass(frozen=True)
class RouteInputs:
    distances_km: np.ndarray
    travel_times_min: np.ndarray
    demand: np.ndarray
    deadlines_min: np.ndarray


def stop_features(
    inputs: RouteInputs,
    current: int,
    elapsed: float,
    visited: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    time_scale = float(inputs.travel_times_min.max()) + 1e-6
    distance_scale = float(inputs.distances_km.max()) + 1e-6
    deadline_slack = np.clip((inputs.deadlines_min - elapsed) / 1440.0, -1, 1)
    features = np.stack(
        [
            inputs.travel_times_min[current] / time_scale,
            inputs.distances_km[current] / distance_scale,
            inputs.demand,
            deadline_slack,
        ],
        axis=1,
    ).astype(np.float32)
    return features, np.asarray(visited, dtype=bool).copy()


def build_route(scorer: StopScorer, inputs: RouteInputs) -> list[int]:
    visited = np.zeros(len(inputs.demand), dtype=bool)
    visited[0] = True
    current = 0
    elapsed = 0.0
    order = [0]
    scorer.eval()

    while not visited.all():
        features, visited_mask = stop_features(inputs, current, elapsed, visited)
        with torch.no_grad():
            logits = scorer(
                torch.from_numpy(features).unsqueeze(0),
                torch.from_numpy(visited_mask).unsqueeze(0),
            )
        next_stop = int(torch.argmax(logits, dim=1).item())
        elapsed += float(inputs.travel_times_min[current, next_stop])
        visited[next_stop] = True
        current = next_stop
        order.append(next_stop)
    return order


def nearest_neighbor_route(inputs: RouteInputs) -> list[int]:
    visited = np.zeros(len(inputs.demand), dtype=bool)
    visited[0] = True
    current = 0
    order = [0]
    while not visited.all():
        candidates = np.flatnonzero(~visited)
        next_stop = int(candidates[np.argmin(inputs.distances_km[current, candidates])])
        visited[next_stop] = True
        current = next_stop
        order.append(next_stop)
    return order


def nearest_neighbor_demonstrations(
    inputs: RouteInputs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    visited = np.zeros(len(inputs.demand), dtype=bool)
    visited[0] = True
    current = 0
    elapsed = 0.0
    feature_rows = []
    visited_rows = []
    actions = []
    while not visited.all():
        features, visited_mask = stop_features(inputs, current, elapsed, visited)
        candidates = np.flatnonzero(~visited_mask)
        action = int(candidates[np.argmin(inputs.distances_km[current, candidates])])
        feature_rows.append(features)
        visited_rows.append(visited_mask)
        actions.append(action)
        elapsed += float(inputs.travel_times_min[current, action])
        visited[action] = True
        current = action
    return (
        np.asarray(feature_rows, dtype=np.float32),
        np.asarray(visited_rows, dtype=bool),
        np.asarray(actions, dtype=np.int64),
    )


def sample_episode(
    instance: "DatasetInstance",
    traffic_multipliers: dict[str, float],
    rng: np.random.Generator,
    node_count: int = DEFAULT_NODE_COUNT,
) -> RouteInputs:
    node_total = len(instance.demand)
    if node_total < node_count:
        raise ValueError(
            f"Route {instance.id} has {node_total} nodes; at least {node_count} are required."
        )
    selected = rng.choice(np.arange(1, node_total), node_count - 1, replace=False)
    indices = np.concatenate(([0], selected))
    multiplier = traffic_multipliers.get(str(instance.hour), 1.0)
    demand = instance.demand[indices] / instance.capacity
    demand[0] = 0.0
    return RouteInputs(
        distances_km=instance.distances_km[np.ix_(indices, indices)],
        travel_times_min=instance.base_travel_times_min[np.ix_(indices, indices)]
        * multiplier,
        demand=demand,
        deadlines_min=instance.deadlines_min[indices],
    )


def train_scorer(
    instances: list["DatasetInstance"],
    traffic_multipliers: dict[str, float],
    *,
    n_episodes: int = 1000,
    epochs: int = 60,
    batch_size: int = 256,
    seed: int = 0,
) -> StopScorer:
    if not instances:
        raise ValueError("At least one training route is required.")
    if n_episodes <= 0 or epochs <= 0 or batch_size <= 0:
        raise ValueError("Training episodes, epochs, and batch size must be positive.")

    rng = np.random.default_rng(seed)
    features = []
    visited = []
    actions = []
    for _ in range(n_episodes):
        instance = instances[int(rng.integers(len(instances)))]
        episode = sample_episode(instance, traffic_multipliers, rng)
        episode_features, episode_visited, episode_actions = (
            nearest_neighbor_demonstrations(episode)
        )
        features.append(episode_features)
        visited.append(episode_visited)
        actions.append(episode_actions)

    feature_tensor = torch.from_numpy(np.concatenate(features))
    visited_tensor = torch.from_numpy(np.concatenate(visited))
    action_tensor = torch.from_numpy(np.concatenate(actions))
    torch.manual_seed(seed)
    scorer = StopScorer()
    optimizer = torch.optim.Adam(scorer.parameters(), lr=1e-3)
    for _ in range(epochs):
        permutation = torch.randperm(len(feature_tensor))
        for start in range(0, len(feature_tensor), batch_size):
            batch_indices = permutation[start : start + batch_size]
            loss = cross_entropy(
                scorer(
                    feature_tensor[batch_indices],
                    visited_tensor[batch_indices],
                ),
                action_tensor[batch_indices],
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    scorer.eval()
    return scorer


def imitation_agreement(scorer: StopScorer, inputs: RouteInputs) -> float:
    features, visited, actions = nearest_neighbor_demonstrations(inputs)
    scorer.eval()
    with torch.no_grad():
        predicted = scorer(
            torch.from_numpy(features),
            torch.from_numpy(visited),
        ).argmax(dim=1)
    return float((predicted == torch.from_numpy(actions)).float().mean().item())
