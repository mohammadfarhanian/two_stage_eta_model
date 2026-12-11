"""Reproduce the two historical splits and evaluate a fresh same-simulator sample."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

import two_stage_eta_model as eta
from eta_model.artifacts import environment, sha256, source_state
from scripts.generate_sample_data import generate_routes

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

SEED = 42
DEVELOPMENT_SEED = 2027
FRESH_SEED = 2028
REPORT_FILES = (
    "metrics.json",
    "model_comparison.csv",
    "model_comparison.png",
    "prediction_errors.png",
    "summary.md",
)


def write_simulation(path: Path, rows: int, seed: int) -> None:
    generate_routes(rows, seed).to_csv(path, index=False, float_format="%.8f", lineterminator="\n")


def fresh_evaluation(
    training_path: Path, fresh_path: Path, iterations: int
) -> tuple[dict, pd.DataFrame]:
    """Use only the original simulation's development rows to fit every candidate."""
    training = eta.read_routes(training_path, require_targets=True)
    development_indices, _ = eta.split_indices(len(training), 0.2, SEED)
    development = training.iloc[development_indices].reset_index(drop=True)
    legacy = eta.fit_two_stage(development, 3, iterations, SEED)
    unadjusted = eta.fit_two_stage(development, 3, iterations, SEED, "none")
    baselines = eta.fit_baselines(development, iterations, SEED)
    fresh = eta.read_routes(fresh_path, require_targets=True)
    if set(training["route_leg_id"]) & set(fresh["route_leg_id"]):
        raise ValueError("Training and fresh route identifiers overlap")
    comparison, predictions = eta.evaluate_holdout(fresh, legacy, baselines, unadjusted)
    record = {
        "protocol": "fresh_same_simulator_sample_v1",
        "rows": {"train": len(development), "test": len(fresh)},
        "training_dataset": {"name": training_path.name, "sha256": sha256(training_path)},
        "evaluation_dataset": {"name": fresh_path.name, "sha256": sha256(fresh_path)},
        "development_positions": development_indices.tolist(),
        "development_route_ids": development["route_leg_id"].tolist(),
        "evaluation_route_ids": fresh["route_leg_id"].tolist(),
        "model_parameters": eta.model_parameters(iterations, SEED),
        "comparison": comparison,
        "limitations": (
            "Same generator; deterministic short-distance cases; not real-world/OOD validation."
        ),
    }
    return record, predictions


def comparison_frame(records: dict) -> pd.DataFrame:
    rows = []
    for dataset, record in records.items():
        metrics = record.get("metrics", record)
        for target, models in metrics["comparison"].items():
            for model, variants in models.items():
                for variant, values in variants.items():
                    rows.append(
                        {
                            "dataset": dataset,
                            "target": target,
                            "unit": "meters" if target == "distance" else "seconds",
                            "model": model,
                            "variant": variant,
                            **values,
                        }
                    )
    frame = pd.DataFrame(rows)
    if not np.isfinite(frame[["mae", "rmse", "r2"]].to_numpy()).all():
        raise ValueError("Nonfinite benchmark metrics")
    return frame


def select_duration(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare raw outputs, including stacking with no upstream or final rules."""
    duration = frame[frame["target"] == "duration"]
    chosen = (
        (duration["model"] != "two_stage_catboost")
        & (duration["variant"] == "before_final_adjustment")
    ) | ((duration["model"] == "two_stage_catboost") & (duration["variant"] == "fully_unadjusted"))
    return duration[chosen]


def plot_comparison(frame: pd.DataFrame, path: Path) -> None:
    selected = select_duration(frame)
    names = [
        "raw_osrm",
        "multiplicative",
        "linear_regression",
        "single_stage_catboost",
        "two_stage_catboost",
    ]
    labels = [
        "Raw OSRM",
        "Multiplicative",
        "Linear regression",
        "Single-stage CatBoost",
        "Two-stage CatBoost",
    ]
    datasets = list(dict.fromkeys(selected["dataset"]))
    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 4.2), sharey=True)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        values = selected[selected["dataset"] == dataset].set_index("model").loc[names, "mae"] / 60
        axis.barh(labels, values, color=["#9098a0", "#527b8b", "#527b8b", "#527b8b", "#204e7a"])
        axis.set_title(dataset.replace("_", " "))
        axis.set_xlabel("Duration MAE (minutes)")
        axis.set_xlim(left=0)
        axis.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.suptitle("Synthetic benchmarks | no route heuristic")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_errors(predictions: pd.DataFrame, path: Path) -> None:
    actual = predictions[eta.DURATION_TARGET].to_numpy() / 60
    raw = predictions["osrm_duration_seconds"].to_numpy() / 60
    stacked = predictions["duration_two_stage_raw_seconds"].to_numpy() / 60
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.scatter(actual, raw - actual, s=12, alpha=0.35, label="Raw OSRM")
    axis.scatter(actual, stacked - actual, s=12, alpha=0.35, label="Unadjusted two-stage")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(
        xlabel="Reference duration (minutes)",
        ylabel="Signed error (minutes)",
        title="Fresh synthetic sample",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_summary(frame: pd.DataFrame, records: dict, path: Path) -> None:
    selected = select_duration(frame)
    lines = [
        "# Benchmark results",
        "",
        "All results use synthetic routes. No real-world accuracy is established.",
        "The two historical splits are exploratory repeated comparisons. "
        "The fresh sample uses seed 2028",
        "and is never passed to fitting; it shares the simulation mechanism with seed 2027.",
        "",
        "Duration results below use no heuristic, "
        "including the separately trained unadjusted stack.",
        "The CSV and JSON include distance results and all legacy-adjusted variants.",
        "",
        "| Dataset | Model | MAE (s) | RMSE (s) | R² | MAE improvement |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in selected.itertuples(index=False):
        improvement = row.mae_improvement_vs_raw_pct
        formatted = f"{improvement:.2f}%" if pd.notna(improvement) else "n/a"
        lines.append(
            f"| {row.dataset} | {row.model} | {row.mae:.2f} | "
            f"{row.rmse:.2f} | {row.r2:.4f} | {formatted} |"
        )
    lines.extend(["", "## Sample sizes", ""])
    for dataset, record in records.items():
        counts = record.get("metrics", record)["rows"]
        lines.append(
            f"- {dataset}: {counts['train']} development, {counts['test']} evaluation rows."
        )
    lines.extend(["", "## Interpretation", ""])
    for dataset, group in selected.groupby("dataset", sort=False):
        best = group.loc[group["mae"].idxmin()]
        stack = group[group["model"] == "two_stage_catboost"].iloc[0]
        lines.append(
            f"- {dataset}: lowest duration MAE is {best['model']} "
            f"({best['mae']:.2f} s); stacked MAE is {stack['mae']:.2f} s."
        )
    lines.extend(
        [
            "",
            "Rankings describe these samples, not statistical significance "
            "or production superiority.",
            "See [metrics.json](metrics.json) for configuration, split IDs and dataset checksums.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    legacy_path: Path, work: Path, reports: Path, rows: int = 1000, iterations: int = 300
) -> dict:
    if work.exists():
        raise ValueError(f"Work directory already exists: {work}")
    if any((reports / name).exists() for name in REPORT_FILES):
        raise ValueError("Report files already exist; choose a fresh report directory")
    if rows < 20 or iterations < 10:
        raise ValueError("Need at least 20 simulated rows and 10 iterations")
    if work.resolve() == reports.resolve():
        raise ValueError("Work and report directories must differ")
    work.mkdir(parents=True)
    sim = work / "synthetic_routes_v1.csv"
    fresh = work / "synthetic_routes_v1_fresh.csv"
    write_simulation(sim, rows, DEVELOPMENT_SEED)
    write_simulation(fresh, rows, FRESH_SEED)
    records = {}
    for label, dataset in (("legacy_fixture", legacy_path), ("simulation_v1", sim)):
        model_dir = work / f"models_{label}"
        holdout = work / f"{label}_holdout.csv"
        eta.train_pipeline(dataset, model_dir, holdout, 0.2, iterations, 3, SEED)
        records[label] = json.loads((model_dir / "metadata.json").read_text())
    records["fresh_simulation"], fresh_predictions = fresh_evaluation(sim, fresh, iterations)
    fresh_predictions.to_csv(work / "fresh_holdout.csv", index=False)
    frame = comparison_frame(records)
    payload = {
        "protocol": "synthetic_comparative_benchmark_v1",
        "configuration": {
            "rows_per_simulation": rows,
            "iterations": iterations,
            "folds": 3,
            "split_seed": SEED,
            "simulation_seed": DEVELOPMENT_SEED,
            "fresh_seed": FRESH_SEED,
        },
        "environment": environment(),
        "source": source_state(),
        "datasets": records,
    }
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    frame.to_csv(reports / "model_comparison.csv", index=False)
    plot_comparison(frame, reports / "model_comparison.png")
    plot_errors(fresh_predictions, reports / "prediction_errors.png")
    write_summary(frame, records, reports / "summary.md")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, default=Path("data/sample_routes.csv"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--iterations", type=int, default=300)
    args = parser.parse_args()
    try:
        run(args.legacy, args.work, args.reports, args.rows, args.iterations)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print((args.reports / "summary.md").read_text())


if __name__ == "__main__":
    main()
