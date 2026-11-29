"""Stage 4 drift, retraining, promotion, and holdout prediction."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mp011.predict import predict_records
from mp011.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    clean_features,
    clean_training_data,
)
from mp011.train import build_estimator, compute_sha256


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
) -> float:
    """Compute PSI with 10 quantile bins derived from the reference values."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) == 1:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_counts = np.histogram(cur, bins=edges)[0] / len(cur)
    ref_counts = np.clip(ref_counts, 1e-6, None)
    cur_counts = np.clip(cur_counts, 1e-6, None)
    return float(np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts)))


def split_later_by_date(later_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split later.csv into first 70 percent and final 30 percent in date order."""
    sorted_later = later_df.copy()
    sorted_later["date"] = pd.to_datetime(sorted_later["date"], errors="coerce")
    sorted_later = sorted_later.sort_values(["date", "record_id"]).reset_index(drop=True)
    split_at = math.floor(len(sorted_later) * 0.70)
    split_at = max(1, min(split_at, len(sorted_later) - 1))
    return sorted_later.iloc[:split_at].copy(), sorted_later.iloc[split_at:].copy()


def _rebuild_v1_model(
    train_df: pd.DataFrame,
    params: dict[str, Any],
    findings: dict[str, Any],
    train_path: Path,
) -> tuple[Pipeline, str]:
    """Recreate v1 from its recorded run when its model artifact is unavailable."""
    tracking = findings.get("tracking", {})
    run_id = tracking.get("v1_run_id") or tracking.get("best_run_id")
    if not run_id:
        raise ValueError("Cannot recover v1: findings.yaml has no v1 MLflow run id.")

    tracking_uri = params["mlflow"]["tracking_uri"]
    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    run_params = run.data.params
    expected_sha = run_params.get("data_sha256")
    actual_sha = compute_sha256(train_path)
    if expected_sha != actual_sha:
        raise ValueError("Cannot recover v1: train.csv SHA-256 does not match its original MLflow run.")

    model_name = run_params.get("model_name")
    model_cfg = params.get("models", {}).get(model_name)
    if model_cfg is None or model_cfg.get("type") != run_params.get("model_type"):
        raise ValueError(f"Cannot recover v1: model configuration for run '{run_id}' is unavailable.")
    for key, value in model_cfg.get("params", {}).items():
        if str(value) != run_params.get(key):
            raise ValueError(f"Cannot recover v1: parameter '{key}' differs from its original run.")

    X, y = clean_training_data(train_df, config=params, findings=findings)
    test_size = float(run_params["test_size"])
    random_state = int(run_params["random_state"])
    X_train, X_validation, y_train, y_validation = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    numeric_cols = params["features"].get("numeric", NUMERIC_FEATURES)
    categorical_cols = params["features"].get("categorical", CATEGORICAL_FEATURES)
    model = Pipeline(
        [
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", build_estimator(model_cfg)),
        ]
    )
    model.fit(X_train, y_train)

    recovered_mae = float(mean_absolute_error(y_validation, model.predict(X_validation)))
    recorded_mae = float(run.data.metrics["val_mae"])
    if not np.isclose(recovered_mae, recorded_mae, rtol=1e-6, atol=1e-6):
        raise ValueError(
            "Recovered v1 does not match its recorded validation MAE "
            f"({recovered_mae:.8f} vs {recorded_mae:.8f})."
        )
    return model, run_id


def run_stage4(params_path: Path) -> dict[str, Any]:
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    train_path = Path(data_cfg["train_path"])
    later_path = Path(data_cfg["later_path"])
    holdout_path = Path(data_cfg["holdout_path"])
    findings_path = Path(data_cfg["findings_path"])

    if not train_path.exists() or not later_path.exists():
        raise FileNotFoundError("Stage 4 requires data/raw/train.csv and data/raw/later.csv.")
    if not holdout_path.exists():
        raise FileNotFoundError("Stage 4 requires data/raw/holdout_features.csv.")

    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)
    holdout_df = pd.read_csv(holdout_path)
    findings = yaml.safe_load(findings_path.read_text(encoding="utf-8")) if findings_path.exists() else {}

    X_train, y_train = clean_training_data(train_df, config=params, findings=findings)
    X_later = clean_features(later_df, config=params, findings=findings)
    y_later = pd.to_numeric(later_df[params["features"]["target"]], errors="coerce")
    later_clean = X_later.copy()
    later_clean[params["features"]["target"]] = y_later

    numeric_cols = params["features"].get("numeric", NUMERIC_FEATURES)
    psi_values = {
        col: population_stability_index(X_train[col], X_later[col], bins=10)
        for col in numeric_cols
        if col in X_train.columns and col in X_later.columns
    }
    most_drifted = max(psi_values, key=psi_values.get) if psi_values else None

    artifacts = params.get("artifacts", {})
    model_path = Path(artifacts.get("model_path", "models/model.joblib"))
    v1_model_path = Path(artifacts.get("v1_model_path", "models/model_v1.joblib"))
    if v1_model_path.exists():
        v1 = joblib.load(v1_model_path)
    else:
        v1, _ = _rebuild_v1_model(train_df, params, findings, train_path)
        v1_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v1, v1_model_path)
    v1_predictions = v1.predict(X_later)
    later_valid = y_later.notna()
    mae_by_group: dict[str, float] = {}
    for line in sorted(later_df["line"].astype(str).unique()):
        mask = later_df["line"].astype(str).eq(line) & later_valid
        if mask.any():
            mae_by_group[line] = float(mean_absolute_error(y_later[mask], v1_predictions[mask.to_numpy()]))
    worst_group = max(mae_by_group, key=mae_by_group.get) if mae_by_group else None

    first_70, last_30 = split_later_by_date(later_df)
    X_first, y_first = clean_training_data(
        pd.concat([train_df, first_70], ignore_index=True),
        config=params,
        findings=findings,
    )
    X_check = clean_features(last_30, config=params, findings=findings)
    y_check = pd.to_numeric(last_30[params["features"]["target"]], errors="coerce")

    mlflow_cfg = params["mlflow"]
    tracking_uri = mlflow_cfg["tracking_uri"]
    registered_name = mlflow_cfg["registered_model_name"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    tracking = findings.get("tracking", {})
    best_model_name = tracking.get("best_model_name")
    best_run_id = tracking.get("best_run_id")
    if best_model_name is None and best_run_id:
        client_before_register = MlflowClient(tracking_uri=tracking_uri)
        best_run = client_before_register.get_run(best_run_id)
        best_model_name = best_run.data.params.get("model_name")
    model_type = None
    model_cfg = None
    if best_model_name:
        model_cfg = params["models"].get(best_model_name)
        model_type = model_cfg.get("type") if model_cfg else None
    if model_cfg is None:
        model_cfg = next(iter(params["models"].values()))

    estimator = build_estimator(model_cfg)
    preprocessor = build_preprocessor(numeric_cols, params["features"]["categorical"])
    v2 = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    v2.fit(X_first, y_first)

    v1_check_mae = float(mean_absolute_error(y_check, v1.predict(X_check)))
    v2_check_mae = float(mean_absolute_error(y_check, v2.predict(X_check)))
    promoted = v2_check_mae <= v1_check_mae * 0.85
    decision = "promote" if promoted else "keep"

    data_sha256 = compute_sha256(train_path)
    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("model_name", "v2_retrain")
        mlflow.log_param("model_type", model_cfg["type"])
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("training_rows", len(X_first))
        mlflow.log_param("promotion_rule", "v2_mae <= 0.85 * v1_mae")
        mlflow.log_metric("mae_check", v2_check_mae)
        mlflow.log_metric("mae_later", v2_check_mae)
        mlflow.sklearn.log_model(
            sk_model=v2,
            name="model",
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    model_uri = f"runs:/{v2_run_id}/model"
    client = MlflowClient(tracking_uri=tracking_uri)
    v2_version = mlflow.register_model(model_uri=model_uri, name=registered_name)
    champion = v2 if promoted else v1
    if promoted:
        client.set_registered_model_alias(
            name=registered_name,
            alias=mlflow_cfg["champion_alias"],
            version=v2_version.version,
        )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, model_path)

    prediction_output = Path("predictions/holdout_predictions.csv")
    prediction_output.parent.mkdir(parents=True, exist_ok=True)
    predictions = predict_records(champion, holdout_df, config=params)
    pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": predictions,
        }
    ).to_csv(prediction_output, index=False)

    findings["monitoring"] = {
        "psi": psi_values,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": v1_check_mae,
        "mae_v2_on_check": v2_check_mae,
        "decision": decision,
    }
    tracking = findings.setdefault("tracking", {})
    tracking["champion_version"] = int(v2_version.version) if promoted else int(
        tracking.get("champion_version", 1)
    )
    tracking["v1_run_id"] = tracking.get("v1_run_id") or tracking.get("best_run_id")
    tracking["v1_registry_version"] = 1
    tracking["v1_model_path"] = v1_model_path.as_posix()
    tracking["v2_run_id"] = v2_run_id
    tracking["v2_registry_version"] = int(v2_version.version)
    tracking["v2_model_path"] = model_path.as_posix() if promoted else None
    findings_path.parent.mkdir(parents=True, exist_ok=True)
    findings_path.write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")

    return {
        "psi": psi_values,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": v1_check_mae,
        "mae_v2_on_check": v2_check_mae,
        "decision": decision,
        "v2_run_id": v2_run_id,
        "v2_version": int(v2_version.version),
        "prediction_output": str(prediction_output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MP011 Stage 4 monitoring and retraining.")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    summary = run_stage4(args.params)
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
