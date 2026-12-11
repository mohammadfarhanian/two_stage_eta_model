import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

import two_stage_eta_model as eta


@pytest.fixture
def routes():
    rng = np.random.default_rng(42)
    n = 48
    distance = rng.uniform(100, 20_000, n)
    duration = distance / 12 + rng.uniform(0, 100, n)
    return pd.DataFrame(
        {
            "route_leg_id": [f"test-{i}" for i in range(n)],
            "osrm_distance_meters": distance,
            "osrm_duration_seconds": duration,
            "from_lat": rng.uniform(44, 45, n),
            "from_lon": rng.uniform(8, 9, n),
            "to_lat": rng.uniform(44, 45, n),
            "to_lon": rng.uniform(8, 9, n),
            eta.DISTANCE_TARGET: distance * 1.05 + rng.uniform(0, 80, n),
            eta.DURATION_TARGET: duration * 1.4 + rng.uniform(0, 50, n),
        }
    )


def test_split_is_deterministic_disjoint_and_complete():
    dev, holdout = eta.split_indices(48, 0.2, 42)
    again_dev, again_holdout = eta.split_indices(48, 0.2, 42)
    np.testing.assert_array_equal(dev, again_dev)
    np.testing.assert_array_equal(holdout, again_holdout)
    assert not set(dev).intersection(holdout)
    assert set(dev).union(holdout) == set(range(48))


def test_oof_excludes_fold_labels(routes):
    features = routes[eta.BASE_FEATURES]
    target = routes[eta.DISTANCE_TARGET]
    _, excluded = next(KFold(n_splits=3, shuffle=True, random_state=42).split(features))
    changed = target.copy()
    changed.iloc[excluded] += 100_000
    original_predictions = eta.make_oof_distance_predictions(features, target, 3, 10, 42)
    changed_predictions = eta.make_oof_distance_predictions(features, changed, 3, 10, 42)
    np.testing.assert_array_equal(original_predictions[excluded], changed_predictions[excluded])
    assert np.isfinite(original_predictions).all()
    assert not np.array_equal(original_predictions, changed_predictions)


def test_oof_coverage_and_training_boundaries(routes, monkeypatch):
    features = routes[eta.BASE_FEATURES]
    target = routes[eta.DISTANCE_TARGET]
    coverage = np.zeros(len(features), dtype=int)

    def fake_fit(train_x, train_y, iterations, random_seed):
        assert train_x.index.equals(train_y.index)
        seen = set(train_x.index)

        class Model:
            def predict(self, x):
                assert not seen.intersection(x.index)
                coverage[x.index] += 1
                return x.index.to_numpy(dtype=float)

        return Model()

    monkeypatch.setattr(eta, "fit_model", fake_fit)
    result = eta.make_oof_distance_predictions(features, target, 3, 10, 42)
    np.testing.assert_array_equal(result, np.arange(len(features)))
    np.testing.assert_array_equal(coverage, np.ones(len(features)))


def test_duration_training_uses_oof_not_reference(routes, monkeypatch):
    fake_oof = np.arange(len(routes), dtype=float) + 100
    monkeypatch.setattr(eta, "make_oof_distance_predictions", lambda *args: fake_oof)
    fitted = []

    def fake_fit(x, y, iterations, random_seed):
        fitted.append((x.copy(), y.copy()))
        return object()

    monkeypatch.setattr(eta, "fit_model", fake_fit)
    eta.fit_two_stage(routes, 3, 10, 42)
    duration_x, duration_y = fitted[0]
    assert list(duration_x.columns) == eta.DURATION_FEATURES
    np.testing.assert_array_equal(duration_x["predicted_distance_meters"], fake_oof)
    pd.testing.assert_series_equal(duration_y, routes[eta.DURATION_TARGET])
    assert eta.DISTANCE_TARGET not in duration_x
    assert list(fitted[1][0].columns) == eta.BASE_FEATURES


def test_holdout_labels_cannot_change_training_or_predictions(routes, tmp_path, monkeypatch):
    development, holdout = eta.split_indices(len(routes), 0.2, 42)
    expected_dev = set(routes.iloc[development]["route_leg_id"])
    # Spy on each top-level fitting entrypoint, preserving real CatBoost training.
    for name in ("fit_two_stage", "fit_baselines"):
        original = getattr(eta, name)

        def checked(frame, *args, _original=original):
            assert set(frame["route_leg_id"]) == expected_dev
            return _original(frame, *args)

        monkeypatch.setattr(eta, name, checked)
    changed = routes.copy()
    changed.loc[holdout, [eta.DISTANCE_TARGET, eta.DURATION_TARGET]] += 50_000
    predictions = []
    metadata = []
    for name, frame in (("original", routes), ("changed", changed)):
        root = tmp_path / name
        root.mkdir()
        source = root / "input.csv"
        output = root / "holdout.csv"
        frame.to_csv(source, index=False)
        metrics = eta.train_pipeline(source, root / "models", output, 0.2, 10, 3, 42)
        assert metrics["rows"] == {"train": len(development), "test": len(holdout)}
        assert set(metrics["comparison"]["duration"]) == {
            "raw_osrm",
            "multiplicative",
            "linear_regression",
            "single_stage_catboost",
            "two_stage_catboost",
        }
        predictions.append(pd.read_csv(output))
        metadata.append(json.loads((root / "models/metadata.json").read_text()))
    cols = ["route_leg_id", "predicted_distance_meters", "predicted_duration_seconds"]
    pd.testing.assert_frame_equal(predictions[0][cols], predictions[1][cols])
    assert metadata[0]["split"] == metadata[1]["split"]
    assert metadata[0]["metrics"]["duration"] != metadata[1]["metrics"]["duration"]
    # The saved models must reproduce holdout predictions without target columns.
    inference = tmp_path / "inference.csv"
    predictions[0].drop(columns=[eta.DISTANCE_TARGET, eta.DURATION_TARGET] + cols[1:]).to_csv(
        inference, index=False
    )
    output = tmp_path / "inference_output.csv"
    eta.predict_routes(inference, tmp_path / "original/models", output)
    pd.testing.assert_frame_equal(pd.read_csv(output)[cols], predictions[0][cols])


def test_invalid_fold_counts(routes):
    for folds in (1, len(routes) + 1):
        with pytest.raises(ValueError, match="folds"):
            eta.make_oof_distance_predictions(
                routes[eta.BASE_FEATURES], routes[eta.DISTANCE_TARGET], folds, 10, 42
            )
