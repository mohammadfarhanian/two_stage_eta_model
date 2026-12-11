# Benchmark results

All results use synthetic routes. No real-world accuracy is established.
The two historical splits are exploratory repeated comparisons. The fresh sample uses seed 2028
and is never passed to fitting; it shares the simulation mechanism with seed 2027.

Duration results below use no heuristic, including the separately trained unadjusted stack.
The CSV and JSON include distance results and all legacy-adjusted variants.

| Dataset | Model | MAE (s) | RMSE (s) | R² | MAE improvement |
|---|---|---:|---:|---:|---:|
| legacy_fixture | raw_osrm | 692.34 | 824.34 | 0.6238 | 0.00% |
| legacy_fixture | multiplicative | 172.77 | 237.99 | 0.9686 | 75.05% |
| legacy_fixture | linear_regression | 165.07 | 219.83 | 0.9732 | 76.16% |
| legacy_fixture | two_stage_catboost | 180.70 | 231.72 | 0.9703 | 73.90% |
| legacy_fixture | single_stage_catboost | 189.05 | 249.10 | 0.9656 | 72.69% |
| simulation_v1 | raw_osrm | 354.35 | 587.57 | 0.8377 | 0.00% |
| simulation_v1 | multiplicative | 300.75 | 447.79 | 0.9057 | 15.13% |
| simulation_v1 | linear_regression | 298.68 | 453.83 | 0.9032 | 15.71% |
| simulation_v1 | two_stage_catboost | 304.21 | 494.60 | 0.8850 | 14.15% |
| simulation_v1 | single_stage_catboost | 301.93 | 502.22 | 0.8814 | 14.79% |
| fresh_simulation | raw_osrm | 361.70 | 559.61 | 0.8320 | 0.00% |
| fresh_simulation | multiplicative | 276.99 | 401.84 | 0.9134 | 23.42% |
| fresh_simulation | linear_regression | 275.79 | 403.36 | 0.9127 | 23.75% |
| fresh_simulation | two_stage_catboost | 287.75 | 435.17 | 0.8984 | 20.45% |
| fresh_simulation | single_stage_catboost | 284.12 | 430.66 | 0.9005 | 21.45% |

## Sample sizes

- legacy_fixture: 400 development, 100 evaluation rows.
- simulation_v1: 800 development, 200 evaluation rows.
- fresh_simulation: 800 development, 1000 evaluation rows.

## Interpretation

- legacy_fixture: lowest duration MAE is linear_regression (165.07 s); stacked MAE is 180.70 s.
- simulation_v1: lowest duration MAE is linear_regression (298.68 s); stacked MAE is 304.21 s.
- fresh_simulation: lowest duration MAE is linear_regression (275.79 s); stacked MAE is 287.75 s.

Rankings describe these samples, not statistical significance or production superiority.
See [metrics.json](metrics.json) for configuration, split IDs and dataset checksums.
