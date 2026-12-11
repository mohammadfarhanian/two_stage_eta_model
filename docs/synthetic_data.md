# Synthetic route data

`data/sample_routes.csv` is the original 500-row synthetic fixture. Its generator is unavailable. The new generator does not reproduce that fixture and does not change it.

`scripts/generate_sample_data.py` creates the distinct simulation scenario `synthetic_routes_v1` using NumPy's seeded random generator. The default configuration is 1,000 rows and seed 2027. Run with the same locked dependency versions, arguments and generator version to reproduce the CSV. The output path must not already exist. Coordinates are simulated around a regional bounding box, not customer addresses or measured routes.

The simulation constructs origin coordinates, a straight-line distance and bearing, then uses spherical geometry to compute destination coordinates. Nominal route length is straight-line distance multiplied by a random detour factor (1.05–1.65). Reference distance introduces random multiplicative variation and respects the straight-line lower bound. Nominal duration uses a simulated nominal speed; reference duration additionally includes latent speed variation, nonnegative delay and measurement noise. These are assumptions, not OSRM calls, measured traffic, or calibrated operating conditions. Ten explicit nominal distance examples (0, 2, 5, 10, 11, 25, 40, 69, 70, 71 meters) exercise the historical heuristic. The rows are shuffled deterministically. This scenario is designed to expose variation and edge cases, not to favor stacking. It cannot establish performance on actual routes.

Generate to an ignored output directory during development:

```bash
uv run python scripts/generate_sample_data.py --rows 1000 --seed 2027 --output outputs/example/synthetic_routes_v1.csv
```

## Evaluation limits

The random 80/20 split measures within-fixture synthetic performance only. Neither benchmark establishes generalization to future time periods, traffic regimes, new geographic areas, vehicles or operational groups. There are no observed timestamps, operational groups, or external reference measurements. The original fixture has already been inspected and its holdout metrics have been viewed. Treat subsequent comparisons on it as repeated benchmark comparisons, not fresh confirmatory tests. Freeze model configurations before the separate simulation evaluation; do not tune based on either reported holdout. Real-world temporal/group/geographic validation requires authorized representative data and a new evaluation protocol; it is deferred. Do not recover private original data.

## Input contract

Training requires all six numeric features and both reference targets; prediction requires only the six features. CSV column names must be unique. CatBoost fitting requires at least two distinct target values in each training partition, including OOF training folds. All required numeric fields must be finite; latitudes and longitudes must be within inclusive geographic bounds; route distances and durations must be nonnegative. If provided, `route_leg_id` must be nonblank and unique (whitespace ignored for duplicate checking). IDs retain their original text and row order. No invalid rows are silently removed. Optional unused columns are passed through; target columns are not required or validated for prediction. Errors identify the offending required field and first few 1-based data-row positions. Physical speed or route-geometry constraints are not imposed on external inputs. Minimum split/fold requirements and the seed/iteration configuration are checked. The generator is not a data-quality filter for real routes.
