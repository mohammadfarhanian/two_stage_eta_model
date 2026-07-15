import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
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


def read_routes(path: Path, require_targets: bool) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = BASE_FEATURES.copy()
    if require_targets:
        required.extend([DISTANCE_TARGET, DURATION_TARGET])

    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    frame = frame.copy()
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    invalid_rows = frame[required].isna().any(axis=1)
    if invalid_rows.any():
        frame = frame.loc[~invalid_rows].reset_index(drop=True)

    if frame.empty:
        raise ValueError("No valid rows remain after numeric validation")

    if (frame["osrm_distance_meters"] < 0).any():
        raise ValueError("osrm_distance_meters cannot be negative")
    if (frame["osrm_duration_seconds"] < 0).any():
        raise ValueError("osrm_duration_seconds cannot be negative")

    return frame


def make_stratify_bins(values: pd.Series) -> pd.Series | None:
    bin_count = min(10, max(2, len(values) // 25))
    try:
        bins = pd.qcut(values, q=bin_count, duplicates="drop")
    except ValueError:
        return None

    counts = bins.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        return None
    return bins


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
    }


def fit_model(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    valid_x: pd.DataFrame | None,
    valid_y: pd.Series | None,
    iterations: int,
    random_seed: int,
) -> CatBoostRegressor:
    model = CatBoostRegressor(**model_parameters(iterations, random_seed))
    if valid_x is None or valid_y is None:
        model.fit(train_x, train_y)
    else:
        model.fit(
            train_x,
            train_y,
            eval_set=(valid_x, valid_y),
            use_best_model=True,
            early_stopping_rounds=max(20, iterations // 8),
        )
    return model


def make_oof_distance_predictions(
    features: pd.DataFrame,
    target: pd.Series,
    folds: int,
    iterations: int,
    random_seed: int,
) -> np.ndarray:
    folds = min(folds, len(features))
    if folds < 2:
        raise ValueError("At least two folds are required")

    predictions = np.zeros(len(features), dtype=float)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_seed)

    for fold_number, (train_index, valid_index) in enumerate(splitter.split(features), start=1):
        model = fit_model(
            features.iloc[train_index],
            target.iloc[train_index],
            features.iloc[valid_index],
            target.iloc[valid_index],
            iterations,
            random_seed + fold_number,
        )
        predictions[valid_index] = model.predict(features.iloc[valid_index])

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


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "r2": float(r2_score(actual_values, predicted_values)),
    }


def build_duration_features(frame: pd.DataFrame, predicted_distance: np.ndarray) -> pd.DataFrame:
    features = frame[
        [
            "osrm_duration_seconds",
            "from_lat",
            "from_lon",
            "to_lat",
            "to_lon",
        ]
    ].copy()
    features.insert(1, "predicted_distance_meters", predicted_distance)
    return features[DURATION_FEATURES]


def train_pipeline(
    input_path: Path,
    model_dir: Path,
    output_path: Path,
    test_size: float,
    iterations: int,
    folds: int,
    random_seed: int,
) -> dict:
    routes = read_routes(input_path, require_targets=True)
    stratify = make_stratify_bins(routes[DURATION_TARGET])
    train_frame, test_frame = train_test_split(
        routes,
        test_size=test_size,
        random_state=random_seed,
        stratify=stratify,
    )
    train_frame = train_frame.reset_index(drop=True)
    test_frame = test_frame.reset_index(drop=True)

    train_distance_x = train_frame[BASE_FEATURES]
    test_distance_x = test_frame[BASE_FEATURES]
    train_distance_y = train_frame[DISTANCE_TARGET]
    test_distance_y = test_frame[DISTANCE_TARGET]

    oof_distance = make_oof_distance_predictions(
        train_distance_x,
        train_distance_y,
        folds,
        iterations,
        random_seed,
    )
    oof_distance = adjust_near_zero(
        oof_distance,
        train_frame["osrm_distance_meters"].to_numpy(),
        zero_threshold=10.0,
        attenuation_distance=70.0,
    )

    distance_model = fit_model(
        train_distance_x,
        train_distance_y,
        test_distance_x,
        test_distance_y,
        iterations,
        random_seed,
    )
    test_distance_prediction = adjust_near_zero(
        distance_model.predict(test_distance_x),
        test_frame["osrm_distance_meters"].to_numpy(),
        zero_threshold=10.0,
        attenuation_distance=70.0,
    )

    train_duration_x = build_duration_features(train_frame, oof_distance)
    test_duration_x = build_duration_features(test_frame, test_distance_prediction)
    duration_model = fit_model(
        train_duration_x,
        train_frame[DURATION_TARGET],
        test_duration_x,
        test_frame[DURATION_TARGET],
        iterations,
        random_seed,
    )
    test_duration_prediction = adjust_near_zero(
        duration_model.predict(test_duration_x),
        test_frame["osrm_distance_meters"].to_numpy(),
        zero_threshold=10.0,
        attenuation_distance=70.0,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    distance_model.save_model(model_dir / "distance_model.cbm")
    duration_model.save_model(model_dir / "duration_model.cbm")

    metrics = {
        "rows": {"train": len(train_frame), "test": len(test_frame)},
        "distance": regression_metrics(test_distance_y, test_distance_prediction),
        "duration": regression_metrics(test_frame[DURATION_TARGET], test_duration_prediction),
    }
    metadata = {
        "base_features": BASE_FEATURES,
        "duration_features": DURATION_FEATURES,
        "distance_target": DISTANCE_TARGET,
        "duration_target": DURATION_TARGET,
        "random_seed": random_seed,
        "metrics": metrics,
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    result = test_frame.copy()
    result["predicted_distance_meters"] = test_distance_prediction
    result["predicted_duration_seconds"] = test_duration_prediction
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return metrics


def predict_routes(input_path: Path, model_dir: Path, output_path: Path) -> int:
    routes = read_routes(input_path, require_targets=False)

    distance_model = CatBoostRegressor()
    distance_model.load_model(model_dir / "distance_model.cbm")
    duration_model = CatBoostRegressor()
    duration_model.load_model(model_dir / "duration_model.cbm")

    predicted_distance = adjust_near_zero(
        distance_model.predict(routes[BASE_FEATURES]),
        routes["osrm_distance_meters"].to_numpy(),
        zero_threshold=10.0,
        attenuation_distance=70.0,
    )
    duration_features = build_duration_features(routes, predicted_distance)
    predicted_duration = adjust_near_zero(
        duration_model.predict(duration_features),
        routes["osrm_distance_meters"].to_numpy(),
        zero_threshold=10.0,
        attenuation_distance=70.0,
    )

    result = routes.copy()
    result["predicted_distance_meters"] = predicted_distance
    result["predicted_duration_seconds"] = predicted_duration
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
    args = build_parser().parse_args()

    if args.command == "train":
        if not 0.05 <= args.test_size <= 0.5:
            raise ValueError("--test-size must be between 0.05 and 0.5")
        if args.iterations < 10:
            raise ValueError("--iterations must be at least 10")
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
