import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

BASE_FEATURES = [
    "osrm_duration_seconds",
    "osrm_distance_meters",
    "from_lat",
    "from_lon",
    "to_lat",
    "to_lon",
]
DURATION_FEATURES = [
    "osrm_duration_seconds",
    "predicted_distance_meters",
    "from_lat",
    "from_lon",
    "to_lat",
    "to_lon",
]
DISTANCE_TARGET = "reference_distance_meters"
DURATION_TARGET = "reference_duration_seconds"
OSRM_COLUMNS = {DISTANCE_TARGET: "osrm_distance_meters", DURATION_TARGET: "osrm_duration_seconds"}


def read_routes(path: Path, require_targets: bool) -> pd.DataFrame:
    """Reject invalid inputs explicitly; never drop or reorder records."""
    try:
        frame = pd.read_csv(
            path, dtype={"route_leg_id": str}, keep_default_na=False, skip_blank_lines=False
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Input CSV is empty") from exc
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("CSV contains unexpected extra fields")
    required = BASE_FEATURES.copy()
    if require_targets:
        required.extend([DISTANCE_TARGET, DURATION_TARGET])
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Input CSV contains no data rows")

    def reject(column: str, invalid: np.ndarray, reason: str) -> None:
        positions = np.flatnonzero(invalid) + 1
        if len(positions):
            examples = ", ".join(map(str, positions[:5]))
            raise ValueError(
                f"{column}: {reason}; {len(positions)} invalid row(s) "
                f"(1-based data rows: {examples})"
            )

    for column in required:
        numeric = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        reject(column, ~np.isfinite(numeric), "expected finite numeric values")
        frame[column] = numeric

    for column, bound in (("from_lat", 90), ("to_lat", 90), ("from_lon", 180), ("to_lon", 180)):
        reject(
            column, np.abs(frame[column].to_numpy()) > bound, f"expected range [-{bound}, {bound}]"
        )
    for column in (
        "osrm_distance_meters",
        "osrm_duration_seconds",
        *((DISTANCE_TARGET, DURATION_TARGET) if require_targets else ()),
    ):
        reject(column, frame[column].to_numpy() < 0, "cannot be negative")

    if "route_leg_id" in frame.columns:
        ids = frame["route_leg_id"].str.strip()
        reject("route_leg_id", (ids.isna() | ids.eq("")).to_numpy(), "identifier cannot be blank")
        reject("route_leg_id", ids.duplicated(keep=False).to_numpy(), "duplicate identifier")
    return frame


def split_indices(row_count: int, test_size: float, random_seed: int) -> tuple:
    """Split row positions without looking at features or reference targets."""
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.05 and 0.5")
    if row_count < 4:
        raise ValueError("At least four rows are required")
    development, holdout = train_test_split(
        np.arange(row_count), test_size=test_size, random_state=random_seed
    )
    if len(holdout) < 2 or len(development) < 2:
        raise ValueError("At least two rows are required in each partition")
    return development, holdout


def model_parameters(iterations: int, random_seed: int) -> dict:
    return {
        "loss_function": "MAE",
        "eval_metric": "MAE",
        "iterations": iterations,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 8,
        "random_seed": random_seed,
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": 2,
    }


def fit_model(
    train_x: pd.DataFrame, train_y: pd.Series, iterations: int, random_seed: int
) -> CatBoostRegressor:
    """Fit a predefined configuration without an external evaluation set."""
    model = CatBoostRegressor(**model_parameters(iterations, random_seed))
    model.fit(train_x, train_y)
    return model


def make_oof_distance_predictions(
    features: pd.DataFrame,
    target: pd.Series,
    folds: int,
    iterations: int,
    random_seed: int,
) -> np.ndarray:
    if len(features) != len(target):
        raise ValueError("Features and target must have the same number of rows")
    if not 2 <= folds <= len(features) or len(features) - int(np.ceil(len(features) / folds)) < 2:
        raise ValueError("Requested folds must leave at least two training rows per fold")

    predictions = np.full(len(features), np.nan)
    coverage = np.zeros(len(features), dtype=int)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_seed)

    for fold_number, (train_index, valid_index) in enumerate(splitter.split(features), start=1):
        model = fit_model(
            features.iloc[train_index],
            target.iloc[train_index],
            iterations,
            random_seed + fold_number,
        )
        predictions[valid_index] = model.predict(features.iloc[valid_index])
        coverage[valid_index] += 1

    if not np.all(coverage == 1) or not np.isfinite(predictions).all():
        raise RuntimeError("Incomplete or invalid out-of-fold predictions")
    return predictions


def adjust_near_zero(
    predictions: np.ndarray,
    osrm_distance: np.ndarray,
    zero_threshold: float,
    attenuation_distance: float,
) -> np.ndarray:
    adjusted = np.maximum(np.asarray(predictions, dtype=float), 0.0)
    distances = np.asarray(osrm_distance, dtype=float)

    same_point = distances <= zero_threshold
    adjusted[same_point] = 0.0

    near_zero = (distances > zero_threshold) & (distances < attenuation_distance)
    adjusted[near_zero] *= distances[near_zero] / attenuation_distance
    return adjusted


def legacy_adjust(predictions: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    return adjust_near_zero(predictions, frame["osrm_distance_meters"].to_numpy(), 10.0, 70.0)


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "r2": float(r2_score(actual_values, predicted_values)),
    }


def build_duration_features(frame: pd.DataFrame, predicted_distance: np.ndarray) -> pd.DataFrame:
    features = frame[["osrm_duration_seconds", "from_lat", "from_lon", "to_lat", "to_lon"]].copy()
    features.insert(1, "predicted_distance_meters", predicted_distance)
    return features[DURATION_FEATURES]


def fit_two_stage(
    development: pd.DataFrame, folds: int, iterations: int, random_seed: int
) -> tuple[CatBoostRegressor, CatBoostRegressor]:
    """Train both stages using development rows only."""
    x = development[BASE_FEATURES]
    y = development[DISTANCE_TARGET]
    oof_distance = make_oof_distance_predictions(x, y, folds, iterations, random_seed)
    # Preserve the historical upstream distance heuristic for CLI compatibility.
    duration_x = build_duration_features(development, legacy_adjust(oof_distance, development))
    duration_model = fit_model(duration_x, development[DURATION_TARGET], iterations, random_seed)
    distance_model = fit_model(x, y, iterations, random_seed)
    return distance_model, duration_model


def predict_two_stage(
    features: pd.DataFrame, distance_model: CatBoostRegressor, duration_model: CatBoostRegressor
) -> tuple[np.ndarray, np.ndarray]:
    """Return outputs before final adjustment; duration uses adjusted upstream distance."""
    distance = distance_model.predict(features[BASE_FEATURES])
    duration_x = build_duration_features(features, legacy_adjust(distance, features))
    return distance, duration_model.predict(duration_x)


def fit_baselines(development: pd.DataFrame, iterations: int, random_seed: int) -> dict:
    """Fit the simple baselines on exactly the same development rows."""
    baselines = {}
    x = development[BASE_FEATURES]
    for target, osrm in OSRM_COLUMNS.items():
        y = development[target]
        # Least-squares scalar with no intercept. Fit using development rows only.
        original = development[osrm].to_numpy(dtype=float)
        denominator = float(original @ original)
        scale = float(original @ y.to_numpy(dtype=float) / denominator) if denominator else 0.0
        linear = LinearRegression().fit(x, y)
        baselines[target] = (scale, linear)
    baselines["single_stage_duration"] = fit_model(
        x, development[DURATION_TARGET], iterations, random_seed
    )
    return baselines


def evaluate_holdout(
    holdout: pd.DataFrame,
    models: tuple[CatBoostRegressor, CatBoostRegressor],
    baselines: dict,
) -> tuple[dict, pd.DataFrame]:
    """Perform prediction first, then read holdout labels exclusively for metrics."""
    x = holdout[BASE_FEATURES]
    distance, duration = predict_two_stage(x, *models)
    adjusted_distance = legacy_adjust(distance, x)
    adjusted_duration = legacy_adjust(duration, x)
    metrics = {}
    result = holdout.copy()
    for target, osrm in OSRM_COLUMNS.items():
        is_distance = target == DISTANCE_TARGET
        name = "distance" if is_distance else "duration"
        raw = x[osrm].to_numpy(dtype=float)
        scale, linear = baselines[target]
        candidates = {
            "raw_osrm": raw,
            "multiplicative": raw * scale,
            "linear_regression": linear.predict(x),
            "two_stage_catboost" if not is_distance else "distance_catboost": (
                distance if is_distance else duration
            ),
        }
        if not is_distance:
            candidates["single_stage_catboost"] = baselines["single_stage_duration"].predict(x)
        actual = holdout[target]
        raw_mae = regression_metrics(actual, raw)["mae"]
        comparison = {}
        for model_name, prediction in candidates.items():
            variants = {"before_final_adjustment": prediction}
            if model_name != "raw_osrm":
                variants["legacy_adjusted"] = legacy_adjust(prediction, x)
            comparison[model_name] = {}
            for variant, values in variants.items():
                scores = regression_metrics(actual, values)
                scores["mae_improvement_vs_raw_pct"] = (
                    100 * (raw_mae - scores["mae"]) / raw_mae if raw_mae else None
                )
                if not is_distance:
                    scores["mae_minutes"] = scores["mae"] / 60
                    scores["rmse_minutes"] = scores["rmse"] / 60
                comparison[model_name][variant] = scores
        metrics[name] = comparison
    result["predicted_distance_meters"] = adjusted_distance
    result["predicted_duration_seconds"] = adjusted_duration
    return metrics, result


def train_pipeline(
    input_path: Path,
    model_dir: Path,
    output_path: Path,
    test_size: float,
    iterations: int,
    folds: int,
    random_seed: int,
) -> dict:
    if iterations < 10:
        raise ValueError("iterations must be at least 10")
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if not 0 <= random_seed <= 2**31 - 1 - folds:
        raise ValueError("random_seed must be nonnegative and leave room for fold seeds")
    routes = read_routes(input_path, require_targets=True)
    development_indices, holdout_indices = split_indices(len(routes), test_size, random_seed)
    development = routes.iloc[development_indices].reset_index(drop=True)
    models = fit_two_stage(development, folds, iterations, random_seed)
    baselines = fit_baselines(development, iterations, random_seed)
    # Neither the holdout features nor labels are passed to any fitting function.
    holdout = routes.iloc[holdout_indices].reset_index(drop=True)
    comparison, result = evaluate_holdout(holdout, models, baselines)

    model_dir.mkdir(parents=True, exist_ok=True)
    models[0].save_model(model_dir / "distance_model.cbm")
    models[1].save_model(model_dir / "duration_model.cbm")

    metrics = {
        "rows": {"train": len(development), "test": len(holdout)},
        "distance": regression_metrics(
            holdout[DISTANCE_TARGET], result["predicted_distance_meters"]
        ),
        "duration": regression_metrics(
            holdout[DURATION_TARGET], result["predicted_duration_seconds"]
        ),
        "comparison": comparison,
        "units": {"distance": "meters", "duration": "seconds"},
        "protocol": "fixed_configuration_target_independent_holdout_v1",
        "note": "Two-stage duration uses legacy-adjusted upstream distance in both variants.",
    }
    split = {
        "test_size": test_size,
        "random_seed": random_seed,
        "folds": folds,
        "development_positions": development_indices.tolist(),
        "holdout_positions": holdout_indices.tolist(),
    }
    if "route_leg_id" in routes:
        split["development_route_ids"] = development["route_leg_id"].astype(str).tolist()
        split["holdout_route_ids"] = holdout["route_leg_id"].astype(str).tolist()
    metadata = {
        "base_features": BASE_FEATURES,
        "duration_features": DURATION_FEATURES,
        "distance_target": DISTANCE_TARGET,
        "duration_target": DURATION_TARGET,
        "random_seed": random_seed,
        "model_parameters": model_parameters(iterations, random_seed),
        "split": split,
        "metrics": metrics,
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return metrics


def predict_routes(input_path: Path, model_dir: Path, output_path: Path) -> int:
    routes = read_routes(input_path, require_targets=False)
    distance_model = CatBoostRegressor()
    distance_model.load_model(model_dir / "distance_model.cbm")
    duration_model = CatBoostRegressor()
    duration_model.load_model(model_dir / "duration_model.cbm")

    distance, duration = predict_two_stage(routes, distance_model, duration_model)
    result = routes.copy()
    result["predicted_distance_meters"] = legacy_adjust(distance, routes)
    result["predicted_duration_seconds"] = legacy_adjust(duration, routes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return len(result)


def add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", type=Path, required=True, help="Input CSV file")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and run a two-stage CatBoost route distance and ETA model"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train", help="Train and evaluate both models")
    add_shared_arguments(train_parser)
    train_parser.add_argument(
        "--output", type=Path, default=Path("outputs/holdout_predictions.csv")
    )
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--iterations", type=int, default=300)
    train_parser.add_argument("--folds", type=int, default=3)
    train_parser.add_argument("--random-seed", type=int, default=42)
    predict_parser = subparsers.add_parser("predict", help="Run inference with saved models")
    add_shared_arguments(predict_parser)
    predict_parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run_command(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def run_command(args: argparse.Namespace) -> None:
    if args.command == "train":
        metrics = train_pipeline(
            args.input,
            args.model_dir,
            args.output,
            args.test_size,
            args.iterations,
            args.folds,
            args.random_seed,
        )
        print(json.dumps(metrics, indent=2))
        print(f"Models saved to {args.model_dir}")
        print(f"Holdout predictions saved to {args.output}")
    else:
        row_count = predict_routes(args.input, args.model_dir, args.output)
        print(f"Wrote {row_count} predictions to {args.output}")


if __name__ == "__main__":
    main()
