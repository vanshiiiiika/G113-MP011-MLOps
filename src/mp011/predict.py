"""Model loading and prediction helpers for MP011."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import mlflow.sklearn
import pandas as pd

from mp011.preprocess import clean_features


def load_joblib_model(model_path: Path | str = "models/model.joblib") -> Any:
    """Load the saved complete preprocessing + model pipeline from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}")
    return joblib.load(path)


def load_champion_from_mlflow(
    registered_model_name: str = "mp011-metro-crowd-model",
    alias: str = "champion",
    tracking_uri: str = "sqlite:///mlflow.db",
) -> Any:
    """Load the @champion model directly from the MLflow Model Registry."""
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{registered_model_name}@{alias}")


def predict_records(
    model: Any,
    records: pd.DataFrame | list[dict[str, Any]] | dict[str, Any],
    config: dict[str, Any] | None = None,
) -> list[float]:
    """Clean input records to the 8 allowed features and return predictions."""
    if isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, list):
        df = pd.DataFrame(records)
    else:
        df = records.copy()

    X = clean_features(df, config=config)
    preds = model.predict(X)
    return [float(p) for p in preds]
