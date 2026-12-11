"""CSV data contract and validation."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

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
    # pandas silently renames duplicate headers, which makes feature selection ambiguous.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if len(header) != len(set(header)):
        raise ValueError("CSV contains duplicate column names")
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
