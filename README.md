# Two-Stage Route ETA Model

A small CatBoost pipeline for correcting route-engine distance and duration estimates.

The model is trained in two stages:

1. Predict a reference route distance from OSRM distance, OSRM duration, and endpoint coordinates.
2. Predict a reference route duration using OSRM duration, the predicted distance, and the same coordinates.

Out-of-fold distance predictions are used while training the duration model. This avoids teaching the second stage with unrealistically accurate in-sample predictions.

## Repository contents

```text
.
├── data/
│   └── sample_routes.csv
├── two_stage_eta_model.py
├── pyproject.toml
├── .gitignore
└── .github/workflows/quality.yml
```

The included CSV is synthetic. It does not contain customer routes, addresses, or production coordinates.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

On Windows:

```powershell
.venv\Scripts\activate
pip install -e .
```

## Train the models

```bash
python two_stage_eta_model.py train \
  --input data/sample_routes.csv \
  --model-dir models \
  --output outputs/holdout_predictions.csv
```

The command writes:

- `models/distance_model.cbm`
- `models/duration_model.cbm`
- `models/metadata.json`
- `outputs/holdout_predictions.csv`

For a faster smoke test, reduce the number of trees:

```bash
python two_stage_eta_model.py train \
  --input data/sample_routes.csv \
  --iterations 30 \
  --folds 2
```

## Run predictions

The prediction input needs these columns:

- `osrm_duration_seconds`
- `osrm_distance_meters`
- `from_lat`
- `from_lon`
- `to_lat`
- `to_lon`

```bash
python two_stage_eta_model.py predict \
  --input data/sample_routes.csv \
  --model-dir models \
  --output outputs/predictions.csv
```

Training additionally requires:

- `reference_distance_meters`
- `reference_duration_seconds`

## Notes

Very short OSRM legs receive a small attenuation, and legs at or below 10 meters are treated as zero-distance movements. This mirrors the practical guard used in the original experiment while keeping it explicit and testable.

The original notebooks, trained model binaries, route test cases, and operational datasets are intentionally excluded from this repository.
