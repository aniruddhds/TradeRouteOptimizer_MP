import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from route_optimizer.data.instances import DatasetInstance, DatasetStore
from route_optimizer.eval.metrics import RouteMetrics, route_metrics
from route_optimizer.policies.scorer import (
    StopScorer,
    build_route,
    imitation_agreement,
    nearest_neighbor_route,
    train_scorer,
)


@dataclass(frozen=True)
class ReproductionRow:
    family: str
    method: str
    route_count: int
    agreement_pct: float
    co2_kg: float
    travel_time_min: float
    on_time_pct: float
    capacity_violations_per_route: float


def select_train_test_routes(
    instances: dict[str, DatasetInstance],
    *,
    test_route_count: int,
    seed: int,
) -> tuple[list[DatasetInstance], list[DatasetInstance]]:
    if test_route_count <= 0 or test_route_count >= len(instances):
        raise ValueError("Test route count must be between 1 and the number of routes - 1.")
    ids = list(instances)
    remaining_indices = list(range(len(ids)))
    test_indices = []
    for episode_seed in range(seed, seed + test_route_count):
        rng = np.random.default_rng(episode_seed)
        position = int(rng.integers(len(remaining_indices)))
        test_indices.append(remaining_indices.pop(position))
    test_index_set = set(test_indices)
    test = [instances[ids[index]] for index in test_indices]
    train = [
        instances[route_id]
        for index, route_id in enumerate(ids)
        if index not in test_index_set
    ]
    return train, test


def reproduce(
    dataset_store: DatasetStore,
    traffic_multipliers: dict[str, float],
    *,
    test_route_count: int = 50,
    split_seed: int = 1000,
    training_seed: int = 0,
    n_episodes: int = 1000,
    epochs: int = 60,
    batch_size: int = 256,
) -> list[ReproductionRow]:
    results = []
    for family in ("amazon", "lpg"):
        family_instances = dataset_store.instances_for(family)
        if len(family_instances) <= test_route_count:
            raise ValueError(
                f"{family} requires more than {test_route_count} routes for a held-out split."
            )
        training, testing = select_train_test_routes(
            family_instances,
            test_route_count=test_route_count,
            seed=split_seed,
        )
        scorer = train_scorer(
            training,
            traffic_multipliers,
            n_episodes=n_episodes,
            epochs=epochs,
            batch_size=batch_size,
            seed=training_seed,
        )
        results.extend(
            evaluate_methods(
                family,
                scorer,
                testing,
                traffic_multipliers,
            )
        )
    return results


def evaluate_methods(
    family: str,
    scorer: StopScorer,
    instances: list[DatasetInstance],
    traffic_multipliers: dict[str, float],
) -> list[ReproductionRow]:
    scorer_values = []
    nearest_values = []
    agreements = []
    for instance in instances:
        inputs = instance.route_inputs(traffic_multipliers)
        scorer_values.append(route_metrics(inputs, build_route(scorer, inputs)))
        nearest_values.append(route_metrics(inputs, nearest_neighbor_route(inputs)))
        agreements.append(imitation_agreement(scorer, inputs))

    return [
        _summary_row(family, "stop_scorer", scorer_values, float(np.mean(agreements)) * 100),
        _summary_row(family, "nearest_neighbor", nearest_values, 100.0),
    ]


def _summary_row(
    family: str,
    method: str,
    metrics: list[RouteMetrics],
    agreement_pct: float,
) -> ReproductionRow:
    return ReproductionRow(
        family=family,
        method=method,
        route_count=len(metrics),
        agreement_pct=agreement_pct,
        co2_kg=float(np.mean([item.co2_kg for item in metrics])),
        travel_time_min=float(np.mean([item.travel_time_min for item in metrics])),
        on_time_pct=float(np.mean([item.on_time_pct for item in metrics])),
        capacity_violations_per_route=float(
            np.mean([item.capacity_violations for item in metrics])
        ),
    )


def write_results(
    rows: list[ReproductionRow],
    output_dir: Path,
    *,
    split_seed: int,
    training_seed: int,
    n_episodes: int,
    epochs: int,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "reproduction_results.csv"
    markdown_path = output_dir / "reproduction_results.md"
    fields = list(asdict(rows[0]))
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)

    headers = [
        "Dataset",
        "Method",
        "Routes",
        "Agreement (%)",
        "CO2 (kg)",
        "Travel time (min)",
        "On-time (%)",
        "Capacity violations / route",
    ]
    markdown_rows = [
        "# Full-route reproduction",
        "",
        f"- Test-route selection seeds: {split_seed}–{split_seed + rows[0].route_count - 1}",
        f"- Training seed: {training_seed}; demonstration episodes: {n_episodes}; epochs: {epochs}",
        "- Agreement is per-action accuracy against nearest-neighbour labels on nearest-neighbour states.",
        "- Route metrics are means over held-out routes; routes are open and do not add a return-to-depot leg.",
        "- Capacity violation is one per route when total normalized delivery demand exceeds vehicle capacity.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        markdown_rows.append(
            "| "
            + " | ".join(
                [
                    row.family,
                    row.method,
                    str(row.route_count),
                    f"{row.agreement_pct:.2f}",
                    f"{row.co2_kg:.2f}",
                    f"{row.travel_time_min:.2f}",
                    f"{row.on_time_pct:.2f}",
                    f"{row.capacity_violations_per_route:.3f}",
                ]
            )
            + " |"
        )
    markdown_path.write_text("\n".join(markdown_rows) + "\n", encoding="utf-8")
    return csv_path, markdown_path


def within_tolerance(
    actual: float,
    expected: float,
    *,
    relative_tolerance: float = 0.01,
    absolute_tolerance: float = 0.01,
) -> bool:
    return abs(actual - expected) <= max(
        abs(expected) * relative_tolerance,
        absolute_tolerance,
    )
