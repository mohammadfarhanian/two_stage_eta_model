import json

import numpy as np
import pandas as pd
import pytest

import two_stage_eta_model as eta
from eta_model.artifacts import load_models, sha256
from eta_model.rules import RouteRules
from scripts.generate_sample_data import generate_routes


def test_legacy_boundaries_and_negative_clipping():
    distances = np.array([0, 10, 10.001, 35, 69, 70, 71, 100])
    values = np.array([100, 100, 100, 100, 100, 100, 100, -3])
    expected = [0, 0, 100 * 10.001 / 70, 50, 100 * 69 / 70, 100, 100, 0]
    np.testing.assert_allclose(RouteRules().apply(values, distances), expected)
    assert values[-1] == -3


@pytest.mark.parametrize(
    "zero,attenuation", [(-1, 70), (10, 10), (70, 10), (0, 0), (np.nan, 70), (10, np.inf)]
)
def test_invalid_thresholds(zero, attenuation):
    with pytest.raises(ValueError, match="thresholds"):
        RouteRules(zero, attenuation)


@pytest.mark.parametrize(
    "values,distances", [([1], [1, 2]), ([np.nan], [1]), ([1], [-1]), ([1], [np.inf])]
)
def test_invalid_rule_arrays(values, distances):
    with pytest.raises(ValueError):
        RouteRules().apply(np.array(values), np.array(distances))


def test_unadjusted_oof_training(monkeypatch):
    frame = generate_routes(25)
    predictions = np.full(len(frame), -20.0)
    monkeypatch.setattr(eta, "make_oof_distance_predictions", lambda *args: predictions)
    fitted = []

    def fake_fit(x, y, iterations, random_seed):
        fitted.append(x.copy())
        return object()

    monkeypatch.setattr(eta, "fit_model", fake_fit)
    eta.fit_two_stage(frame, 3, 10, 42, "none")
    np.testing.assert_array_equal(fitted[0]["predicted_distance_meters"], predictions)
    eta.fit_two_stage(frame, 3, 10, 42, "legacy")
    np.testing.assert_array_equal(fitted[2]["predicted_distance_meters"], np.zeros(len(frame)))


@pytest.fixture(scope="module")
def artifact_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    frame = generate_routes(80)
    frame.to_csv(root / "input.csv", index=False)
    for mode in ("legacy", "none"):
        eta.train_pipeline(
            root / "input.csv", root / mode, root / f"{mode}.csv", 0.2, 10, 3, 42, mode
        )
    return root


@pytest.mark.parametrize("mode", ["legacy", "none"])
def test_modes_roundtrip(artifact_root, mode, tmp_path):
    root = artifact_root
    metadata = json.loads((root / mode / "metadata.json").read_text())
    assert metadata["schema_version"] == 2
    assert metadata["postprocessing"]["mode"] == mode
    assert metadata["dataset"]["sha256"] == sha256(root / "input.csv")
    assert metadata["environment"]["catboost"]
    assert metadata["dataset"]["rows"] == 80
    frame = pd.read_csv(root / f"{mode}.csv")
    cols = ["predicted_distance_meters", "predicted_duration_seconds"]
    frame[eta.BASE_FEATURES + ["route_leg_id"]].to_csv(tmp_path / "input.csv", index=False)
    assert eta.predict_routes(tmp_path / "input.csv", root / mode, tmp_path / "out.csv") == len(
        frame
    )
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "out.csv")[cols], frame[cols])
    scores = metadata["metrics"]["comparison"]["duration"]["two_stage_catboost"]
    expected = scores["legacy_adjusted" if mode == "legacy" else "fully_unadjusted"]
    assert metadata["metrics"]["duration"]["mae"] == expected["mae"]
    assert set(scores) == {"before_final_adjustment", "legacy_adjusted", "fully_unadjusted"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 1),
        ("base_features", []),
        ("model_format", "pickle"),
        ("postprocessing", {"mode": "legacy"}),
        ("model_sha256", {}),
    ],
)
def test_bad_metadata(artifact_root, tmp_path, field, value):
    metadata = json.loads((artifact_root / "legacy/metadata.json").read_text())
    metadata[field] = value
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_models(tmp_path)


def test_corrupted_model(artifact_root, tmp_path):
    for name in ("metadata.json", "distance_model.cbm", "duration_model.cbm"):
        (tmp_path / name).write_bytes((artifact_root / "legacy" / name).read_bytes())
    with (tmp_path / "distance_model.cbm").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_models(tmp_path)


def test_model_feature_order_mismatch(artifact_root, tmp_path):
    root = artifact_root / "legacy"
    # Even if the manifest hash matches, a distance model cannot serve as stage two.
    for name in ("distance_model.cbm", "duration_model.cbm"):
        (tmp_path / name).write_bytes((root / "distance_model.cbm").read_bytes())
    metadata = json.loads((root / "metadata.json").read_text())
    metadata["model_sha256"]["duration_model.cbm"] = sha256(tmp_path / "duration_model.cbm")
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="feature mismatch"):
        load_models(tmp_path)
