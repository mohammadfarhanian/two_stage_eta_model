"""Generate a separate, versioned simulation; not real OSRM or observed trips."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIO = "synthetic_routes_v1"


def generate_routes(rows: int = 1000, seed: int = 2027) -> pd.DataFrame:
    if rows < 20:
        raise ValueError("rows must be at least 20 to include the short-route examples")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 2**32 - 1")
    rng = np.random.default_rng(seed)
    # Simulated straight-line geometry around a fictional regional operating area.
    start_lat = rng.uniform(44.0, 45.0, rows)
    start_lon = rng.uniform(8.0, 9.0, rows)
    straight = rng.uniform(100, 30_000, rows)
    bearing = rng.uniform(0, 2 * np.pi, rows)
    detour = rng.uniform(1.05, 1.65, rows)
    nominal_distance = straight * detour
    # Include deterministic edge cases in the observed routing-engine distances.
    short = np.array([0.0, 2.0, 5.0, 10.0, 11.0, 25.0, 40.0, 69.0, 70.0, 71.0])
    nominal_distance[: len(short)] = short
    straight[: len(short)] = short / detour[: len(short)]
    # Spherical destination calculation (Earth radius in meters).
    lat = np.radians(start_lat)
    lon = np.radians(start_lon)
    arc = straight / 6_371_000
    end_lat = np.arcsin(np.sin(lat) * np.cos(arc) + np.cos(lat) * np.sin(arc) * np.cos(bearing))
    end_lon = lon + np.arctan2(
        np.sin(bearing) * np.sin(arc) * np.cos(lat),
        np.cos(arc) - np.sin(lat) * np.sin(end_lat),
    )
    # Reference distance differs modestly from the nominal engine measurement.
    # Enforce the geometry's lower bound, not a particular learned-model ranking.
    reference_distance = np.maximum(straight, nominal_distance * rng.normal(1.04, 0.045, rows))
    nominal_speed = rng.uniform(7, 23, rows)
    osrm_duration = nominal_distance / nominal_speed
    # Hidden route-specific speed/delay variation is intentionally not exposed as a feature.
    speed_multiplier = rng.uniform(0.65, 1.15, rows)
    delay = rng.gamma(2.0, 30.0, rows) * np.minimum(nominal_distance / 300, 1)
    reference_duration = np.maximum(
        0,
        reference_distance / (nominal_speed * speed_multiplier)
        + delay
        + rng.normal(0, 20, rows) * np.minimum(nominal_distance / 300, 1),
    )
    frame = pd.DataFrame(
        {
            "route_leg_id": [f"sim-v1-{seed}-{i:06d}" for i in range(rows)],
            "from_lat": start_lat,
            "from_lon": start_lon,
            "to_lat": np.degrees(end_lat),
            "to_lon": np.degrees(end_lon),
            "osrm_distance_meters": nominal_distance,
            "osrm_duration_seconds": osrm_duration,
            "reference_distance_meters": reference_distance,
            "reference_duration_seconds": reference_duration,
        }
    )
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_routes_v1.csv"))
    args = parser.parse_args()
    try:
        frame = generate_routes(args.rows, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Never overwrite the historical fixture or any existing output.
        with args.output.open("x", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False, float_format="%.8f", lineterminator="\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{SCENARIO}: {len(frame)} rows, seed={args.seed}, output={args.output}")


if __name__ == "__main__":
    main()
