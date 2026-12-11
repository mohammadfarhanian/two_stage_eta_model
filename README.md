# Two-Stage Route ETA Model

A comparative machine learning study of route distance and travel-time correction using OSRM-like estimates and endpoint coordinates. The project tests whether an out-of-fold CatBoost distance model improves downstream ETA estimation enough to justify stacking.

## Results

The original 500-route synthetic fixture and a reproducible 1,000-route simulation use identical fixed model configurations and target-independent 80/20 splits. The final benchmark also evaluates a fresh sample from the same simulator, without fitting on its rows.

![Duration MAE comparison](reports/model_comparison.png)

See the [measured results](reports/summary.md), [complete comparison CSV](reports/model_comparison.csv) and [configuration and metrics](reports/metrics.json). The plotted comparison excludes the historical route heuristic for every model. The full report includes both adjusted and unadjusted results and distance metrics.

In the original two experiments, linear regression achieved lower duration MAE than either CatBoost architecture. A distance correction stage is not inherently useful for ETA: upstream error can propagate and predicted distance is derived from the same input features. The two-stage approach is retained as an experiment, not advertised as the best model.

## Method

```mermaid
flowchart LR
    A[OSRM-like estimates and coordinates] --> B[Development / holdout split]
    B --> C[Development rows]
    C --> D[OOF distance predictions]
    D --> E[Fit duration model]
    C --> F[Fit final distance model]
    B --> G[Holdout features]
    G --> F
    F --> H[Predicted distance]
    H --> I[Duration inference]
    G --> I
    E --> I
    I --> J[Evaluate against holdout labels]
    B --> K[Holdout labels]
    K --> J
```

- Stage 1 predicts reference route distance; stage 2 predicts reference duration using predicted distance, routing duration and endpoint coordinates.
- Three-fold OOF predictions are generated without held-out fold labels in fitting or model selection. The final holdout is never used for fitting or early stopping.
- Raw OSRM-like estimates, multiplicative correction, linear regression and single-stage CatBoost are evaluated on the same observations. Model configurations are fixed (300 iterations, depth 6, MAE objective, seed 42); no holdout tuning is performed.
- A historical 10–70 m near-zero rule is evaluated separately from the fully unadjusted stack. Its effectiveness in real operations is unknown.

## Run locally

Python 3.12 and [uv](https://docs.astral.sh/uv/) are the reference environment. CPU only; no routing service credentials required.

```bash
uv sync --locked --extra dev --python 3.12
uv run --locked --extra dev python -m pytest -q
uv run --locked --extra dev ruff check .
uv run --locked --extra dev ruff format --check .
```

Train using the original fixture:

```bash
uv run --locked python two_stage_eta_model.py train \
  --input data/sample_routes.csv \
  --model-dir models/example \
  --output outputs/holdout_predictions.csv
```

This saves two native CatBoost CBM models and versioned metadata. `--postprocessing none` saves the separately trained unadjusted stack; the default `legacy` mode preserves the historical behavior. Unadjusted outputs can be negative and are diagnostic rather than deployment-ready.

Run inference:

```bash
uv run --locked python two_stage_eta_model.py predict \
  --input data/sample_routes.csv \
  --model-dir models/example \
  --output outputs/predictions.csv
```

Prediction accepts six numeric fields: `osrm_duration_seconds`, `osrm_distance_meters`, `from_lat`, `from_lon`, `to_lat`, `to_lon`. Training also requires `reference_distance_meters` and `reference_duration_seconds`. An optional unique `route_leg_id` is preserved, as is input order. Invalid required values produce explicit errors.

## Reproduce the benchmark

```bash
uv run --locked --extra dev python -m scripts.run_benchmarks \
  --work outputs/reproduction --reports outputs/reproduction_reports
```

The command writes metrics, comparisons and figures from actual training and prediction; choose unused output paths. The original fixture is not overwritten. The reproducible simulation uses seed 2027, and the fresh evaluation uses seed 2028 with models fitted only on the seed-2027 development rows. The fresh sample shares the same data-generating assumptions; it is not an external geographic or temporal test. The original two holdouts have been inspected before, and their repeated results are exploratory.

## Scope and limitations

The included data are synthetic, not actual OSRM responses, customer trips or observed traffic. The original fixture's generation code is unavailable. The new simulator includes geometry, detours, speed variation, noise and short-route examples. There are no observed timestamps, live traffic features or operational groups. Real deployment would require authorized representative measurements, temporal/geographic validation and an independently defined model-selection protocol.

- [Synthetic data assumptions and input contract](docs/synthetic_data.md)
- [Model artifact contract and short-route experiment](docs/model_contract.md)
- [Technical decisions and validation](docs/technical_notes.md)

Original operational data, notebooks and trained binaries are not included.
