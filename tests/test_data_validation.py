import numpy as np
import pandas as pd
import pytest

import two_stage_eta_model as eta
from scripts.generate_sample_data import generate_routes


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("osrm_duration_seconds", "bad", "finite numeric"),
        ("osrm_distance_meters", "", "finite numeric"),
        ("osrm_distance_meters", "NaN", "finite numeric"),
        ("osrm_duration_seconds", "inf", "finite numeric"),
        ("reference_duration_seconds", "-inf", "finite numeric"),
        ("from_lat", 91, "expected range"),
        ("to_lat", -91, "expected range"),
        ("from_lon", 181, "expected range"),
        ("to_lon", -181, "expected range"),
        ("osrm_duration_seconds", -1, "cannot be negative"),
        ("osrm_distance_meters", -1, "cannot be negative"),
        (eta.DISTANCE_TARGET, -1, "cannot be negative"),
        (eta.DURATION_TARGET, -1, "cannot be negative"),
    ],
)
def test_invalid_values(tmp_path, column, value, message):
    frame = generate_routes(25).astype(object)
    frame.loc[2, column] = value
    path = tmp_path / "routes.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message) as exc:
        eta.read_routes(path, True)
    assert column in str(exc.value)
    assert "data rows: 3" in str(exc.value)


def test_missing_columns_and_empty_inputs(tmp_path):
    path = tmp_path / "routes.csv"
    frame = generate_routes(25)
    frame.drop(columns=[eta.DURATION_TARGET]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        eta.read_routes(path, True)
    frame.iloc[:0].to_csv(path, index=False)
    with pytest.raises(ValueError, match="no data rows"):
        eta.read_routes(path, True)
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        eta.read_routes(path, True)


@pytest.mark.parametrize("blank", [True, False])
def test_identifier_validation(tmp_path, blank):
    frame = generate_routes(25)
    frame.loc[1, "route_leg_id"] = "  " if blank else " " + frame.loc[0, "route_leg_id"]
    path = tmp_path / "routes.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="blank" if blank else "duplicate"):
        eta.read_routes(path, True)


def test_prediction_input_order_and_id_strings(tmp_path):
    frame = generate_routes(25).drop(columns=[eta.DISTANCE_TARGET, eta.DURATION_TARGET])
    frame["route_leg_id"] = [f"{i:04d}" for i in range(len(frame))]
    frame.loc[0, "route_leg_id"] = "NA"
    frame.loc[1, ["from_lat", "from_lon"]] = [-90, 180]
    frame.loc[2, ["to_lat", "to_lon"]] = [90, -180]
    path = tmp_path / "routes.csv"
    frame.to_csv(path, index=False)
    result = eta.read_routes(path, False)
    assert result["route_leg_id"].tolist() == frame["route_leg_id"].tolist()
    np.testing.assert_allclose(result[eta.BASE_FEATURES], frame[eta.BASE_FEATURES])
    frame.drop(columns=["route_leg_id"]).to_csv(path, index=False)
    assert len(eta.read_routes(path, False)) == len(frame)


@pytest.mark.parametrize(
    "iterations,folds,seed", [(9, 3, 42), (10, 1, 42), (10, 3, -1), (10, 3, 2**32)]
)
def test_invalid_train_configuration(tmp_path, iterations, folds, seed):
    with pytest.raises(ValueError):
        eta.train_pipeline(
            tmp_path / "missing.csv", tmp_path, tmp_path / "out.csv", 0.2, iterations, folds, seed
        )


def test_generator_reproducibility_and_edge_cases(tmp_path):
    frame = generate_routes(100, 123)
    pd.testing.assert_frame_equal(frame, generate_routes(100, 123))
    assert not frame.equals(generate_routes(100, 124))
    assert frame["route_leg_id"].is_unique
    assert {0, 10, 11, 25, 40, 69, 70, 71}.issubset(set(frame["osrm_distance_meters"]))
    path = tmp_path / "routes.csv"
    frame.to_csv(path, index=False)
    assert len(eta.read_routes(path, True)) == 100


@pytest.mark.parametrize("rows,seed", [(19, 42), (100, -1), (100, 2**32)])
def test_generator_invalid_arguments(rows, seed):
    with pytest.raises(ValueError):
        generate_routes(rows, seed)


def test_extra_fields_rejected(tmp_path):
    path = tmp_path / "routes.csv"
    frame = generate_routes(25)
    lines = frame.to_csv(index=False).splitlines()
    path.write_text("\n".join([lines[0], *(line + ",extra" for line in lines[1:])]) + "\n")
    with pytest.raises(ValueError, match="extra fields"):
        eta.read_routes(path, True)


def test_duplicate_column_names_rejected(tmp_path):
    path = tmp_path / "duplicate.csv"
    frame = generate_routes(25)
    frame.insert(0, eta.BASE_FEATURES[0], frame[eta.BASE_FEATURES[0]], allow_duplicates=True)
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate column names"):
        eta.read_routes(path, True)


@pytest.mark.parametrize("target", [eta.DISTANCE_TARGET, eta.DURATION_TARGET])
def test_constant_training_target_rejected(tmp_path, target):
    path = tmp_path / "constant.csv"
    frame = generate_routes(25)
    frame[target] = 0.0
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="must contain at least two distinct values"):
        eta.train_pipeline(path, tmp_path / "models", tmp_path / "out.csv", 0.2, 10, 3, 42)
    assert not (tmp_path / "models").exists()
