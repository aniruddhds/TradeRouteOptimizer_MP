import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from route_optimizer.config import ProjectConfig, load_config
from route_optimizer.data.instances import load_dataset_store
from route_optimizer.eval.reproduction import (
    ReproductionRow,
    reproduce,
    within_tolerance,
    write_results,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce deterministic full-route results.")
    parser.add_argument("--config", default=str(ROOT / "config" / "default.toml"))
    parser.add_argument(
        "--record-baseline",
        action="store_true",
        help="Replace the reference results used for later tolerance checks.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    traffic_path = config.paths["traffic_multipliers"]
    with traffic_path.open(encoding="utf-8") as file:
        traffic_multipliers = json.load(file)

    dataset_store = load_dataset_store(config.paths)
    settings = config.reproduction
    rows = reproduce(
        dataset_store,
        traffic_multipliers,
        test_route_count=int(settings.get("test_route_count", 50)),
        split_seed=int(settings.get("split_seed", 1000)),
        training_seed=int(settings.get("training_seed", 0)),
        n_episodes=int(settings.get("training_episodes", 1000)),
        epochs=int(settings.get("training_epochs", 60)),
        batch_size=int(settings.get("batch_size", 256)),
    )
    csv_path, markdown_path = write_results(
        rows,
        config.outputs_dir,
        split_seed=int(settings.get("split_seed", 1000)),
        training_seed=int(settings.get("training_seed", 0)),
        n_episodes=int(settings.get("training_episodes", 1000)),
        epochs=int(settings.get("training_epochs", 60)),
    )
    reference_path = config.outputs_dir / "reproduction_reference.csv"
    if args.record_baseline or not reference_path.exists():
        _write_reference(rows, reference_path)
        print(f"Recorded baseline: {reference_path}")
    else:
        _verify_reference(rows, reference_path, config)
        print(f"Tolerance check passed against {reference_path}")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {markdown_path}")
    return 0


def _write_reference(rows: list[ReproductionRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].__dict__))
        writer.writeheader()
        writer.writerows(row.__dict__ for row in rows)


def _verify_reference(
    rows: list[ReproductionRow],
    path: Path,
    config: ProjectConfig,
) -> None:
    with path.open(newline="", encoding="utf-8") as file:
        reference = {
            (row["family"], row["method"]): row for row in csv.DictReader(file)
        }
    settings = config.reproduction
    relative = float(settings.get("relative_tolerance", 0.01))
    percentage_points = float(settings.get("percentage_point_tolerance", 1.0))
    capacity_tolerance = float(settings.get("capacity_tolerance", 0.01))
    fields = {
        "co2_kg": 0.0,
        "travel_time_min": 0.0,
        "agreement_pct": percentage_points,
        "on_time_pct": percentage_points,
        "capacity_violations_per_route": capacity_tolerance,
    }
    failures = []
    for row in rows:
        key = (row.family, row.method)
        if key not in reference:
            failures.append(f"Missing reference row {key}.")
            continue
        expected = reference[key]
        if int(expected["route_count"]) != row.route_count:
            failures.append(
                f"{key} route count: {row.route_count} differs from "
                f"{expected['route_count']}."
            )
        for field, absolute in fields.items():
            actual_value = float(getattr(row, field))
            expected_value = float(expected[field])
            if not within_tolerance(
                actual_value,
                expected_value,
                relative_tolerance=relative,
                absolute_tolerance=absolute,
            ):
                failures.append(
                    f"{key} {field}: {actual_value:.4f} differs from "
                    f"{expected_value:.4f} beyond tolerance."
                )
    if failures:
        raise RuntimeError("Reproduction tolerance check failed:\n" + "\n".join(failures))


if __name__ == "__main__":
    raise SystemExit(main())
