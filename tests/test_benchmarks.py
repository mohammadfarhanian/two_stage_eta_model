import json

import pandas as pd
import pytest

from scripts.run_benchmarks import REPORT_FILES, run, select_duration, write_simulation


def test_report_generation(tmp_path):
    legacy = tmp_path / "fixture.csv"
    write_simulation(legacy, 60, 99)
    work, reports = tmp_path / "work", tmp_path / "reports"
    payload = run(legacy, work, reports, rows=60, iterations=10)
    assert all((reports / name).stat().st_size > 0 for name in REPORT_FILES)
    assert json.loads((reports / "metrics.json").read_text()) == payload
    fresh = payload["datasets"]["fresh_simulation"]
    original = payload["datasets"]["simulation_v1"]
    assert fresh["rows"] == {"train": 48, "test": 60}
    assert fresh["development_route_ids"] == original["split"]["development_route_ids"]
    assert not set(fresh["development_route_ids"]) & set(fresh["evaluation_route_ids"])
    comparison = pd.read_csv(reports / "model_comparison.csv")
    assert len(select_duration(comparison)) == 15
    assert set(comparison["target"]) == {"distance", "duration"}
    assert (reports / "model_comparison.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="already exists"):
        run(legacy, work, reports, rows=60, iterations=10)


def test_report_destination_protected(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    existing = reports / "metrics.json"
    existing.write_text("preserve me")
    with pytest.raises(ValueError, match="Report files already exist"):
        run(tmp_path / "missing.csv", tmp_path / "work", reports)
    assert existing.read_text() == "preserve me"
