"""Versioned CatBoost artifact contract; no pickle or executable metadata."""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from catboost import CatBoostError, CatBoostRegressor

from eta_model.data import BASE_FEATURES, DISTANCE_TARGET, DURATION_FEATURES, DURATION_TARGET
from eta_model.rules import LEGACY_RULES

SCHEMA_VERSION = 2
MODEL_FILES = ("distance_model.cbm", "duration_model.cbm")
MODES = ("legacy", "none")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return _digest(stream)


def _digest(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def rule_contract(mode: str) -> dict:
    if mode not in MODES:
        raise ValueError(f"Unknown postprocessing mode: {mode}")
    return {
        "mode": mode,
        "zero_threshold_meters": LEGACY_RULES.zero_threshold,
        "attenuation_distance_meters": LEGACY_RULES.attenuation_distance,
        "upstream_distance_adjusted": mode == "legacy",
        "final_distance_adjusted": mode == "legacy",
        "final_duration_adjusted": mode == "legacy",
    }


def source_state() -> dict:
    try:
        root = Path(__file__).resolve().parents[1]
        head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return {"commit": head, "working_tree_dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_dirty": None}


def environment() -> dict:
    return {
        "python": platform.python_version(),
        **{name: version(name) for name in ("catboost", "numpy", "pandas", "scikit-learn")},
    }


def load_models(model_dir: Path) -> tuple[CatBoostRegressor, CatBoostRegressor, str]:
    try:
        metadata = json.loads((model_dir / "metadata.json").read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read model metadata: {exc}") from exc
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("schema_version")) is not int
        or metadata["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("Unsupported model metadata schema; retrain with this version")
    expected = {
        "model_format": "catboost_native_cbm",
        "base_features": BASE_FEATURES,
        "duration_features": DURATION_FEATURES,
        "distance_target": DISTANCE_TARGET,
        "duration_target": DURATION_TARGET,
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"Incompatible model metadata: {field}")
    rules = metadata.get("postprocessing")
    if not isinstance(rules, dict) or rules.get("mode") not in MODES:
        raise ValueError("Invalid postprocessing metadata")
    mode = rules["mode"]
    if rules != rule_contract(mode):
        raise ValueError("Incompatible postprocessing metadata")
    hashes = metadata.get("model_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(MODEL_FILES):
        raise ValueError("Invalid model checksum metadata")
    models = []
    for name, features in zip(MODEL_FILES, (BASE_FEATURES, DURATION_FEATURES), strict=True):
        path = model_dir / name
        if sha256(path) != hashes[name]:
            raise ValueError(f"Model checksum mismatch: {name}")
        model = CatBoostRegressor()
        try:
            model.load_model(path)
        except CatBoostError as exc:
            raise ValueError(f"Cannot load {name}: {exc}") from exc
        if model.feature_names_ != features:
            raise ValueError(f"Model feature mismatch: {name}")
        models.append(model)
    return models[0], models[1], mode
