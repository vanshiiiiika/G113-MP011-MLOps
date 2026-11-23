"""Stage 2 model training, MLflow tracking, and model registry script for MP011."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mp011.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    clean_training_data,
)

MODEL_REGISTRY = {
    "Ridge": Ridge,
    "RandomForestRegressor": RandomForestRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
}


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def build_estimator(model_cfg: dict[str, Any]) -> Any:
    """Instantiate a CPU-compatible scikit-learn regressor from config."""
    model_type = model_cfg["type"]
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model type '{model_type}'. Choose from {list(MODEL_REGISTRY)}.")
    return MODEL_REGISTRY[model_type](**model_cfg.get("params", {}))


def train_and_select(
    train_df: pd.DataFrame,
    params: dict[str, Any],
    data_sha256: str,
    findings: dict[str, Any] | None = None,
    tracking_uri: str | None = None,
    model_output_path: Path | None = None,
) -> dict[str, Any]:
    """Train all configured models, log to MLflow, register champion, and save joblib."""
    features_cfg = params.get("features", {})
    numeric_cols = features_cfg.get("numeric", NUMERIC_FEATURES)
    categorical_cols = features_cfg.get("categorical", CATEGORICAL_FEATURES)

    X, y = clean_training_data(train_df, config=params, findings=findings)

    train_cfg = params.get("training", {})
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=float(train_cfg.get("test_size", 0.2)),
        random_state=int(train_cfg.get("random_state", 42)),
    )

    mlflow_cfg = params.get("mlflow", {})
    uri = tracking_uri or mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "mp011-metro-crowd")
    registered_model_name = mlflow_cfg.get("registered_model_name", "mp011-metro-crowd-model")
    champion_alias = mlflow_cfg.get("champion_alias", "champion")

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    models_cfg = params.get("models", {})
    if len(models_cfg) < 3:
        raise ValueError("At least 3 model configurations are required in params.yaml.")

    best_result: dict[str, Any] | None = None
    all_runs: list[dict[str, Any]] = []

    for model_name, model_cfg in models_cfg.items():
        preprocessor = build_preprocessor(numeric_cols, categorical_cols)
        estimator = build_estimator(model_cfg)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        with mlflow.start_run(run_name=model_name) as run:
            pipeline.fit(X_train, y_train)
            val_preds = pipeline.predict(X_val)
            val_mae = float(mean_absolute_error(y_val, val_preds))

            mlflow.log_param("model_name", model_name)
            mlflow.log_param("model_type", model_cfg["type"])
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("test_size", float(train_cfg.get("test_size", 0.2)))
            mlflow.log_param("random_state", int(train_cfg.get("random_state", 42)))
            for p_key, p_val in model_cfg.get("params", {}).items():
                mlflow.log_param(p_key, p_val)

            mlflow.log_metric("val_mae", val_mae)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
            )

            run_info = {
                "model_name": model_name,
                "run_id": run.info.run_id,
                "val_mae": val_mae,
                "pipeline": pipeline,
            }
            all_runs.append(run_info)
            if best_result is None or val_mae < best_result["val_mae"]:
                best_result = run_info

    assert best_result is not None

    # Register best model and assign champion alias
    model_uri = f"runs:/{best_result['run_id']}/model"
    reg_version = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
    client = MlflowClient(tracking_uri=uri)
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=champion_alias,
        version=reg_version.version,
    )

    # Save complete preprocessing + model pipeline to joblib
    out_path = model_output_path or Path(params.get("artifacts", {}).get("model_path", "models/model.joblib"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_result["pipeline"], out_path)

    return {
        "experiment_name": experiment_name,
        "best_run_id": best_result["run_id"],
        "best_model_name": best_result["model_name"],
        "best_val_mae": best_result["val_mae"],
        "registered_model_name": registered_model_name,
        "champion_version": int(reg_version.version),
        "model_path": str(out_path),
        "runs": [{k: v for k, v in r.items() if k != "pipeline"} for r in all_runs],
    }


def update_findings_tracking(findings_path: Path, summary: dict[str, Any]) -> None:
    """Update only the tracking section of reports/findings.yaml."""
    if not findings_path.exists():
        return
    with findings_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    tracking = data.setdefault("tracking", {})
    tracking["experiment_name"] = summary["experiment_name"]
    tracking["best_run_id"] = summary["best_run_id"]
    tracking["registered_model_name"] = summary["registered_model_name"]
    tracking["champion_version"] = summary["champion_version"]

    with findings_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def main() -> None:
    """CLI entry point for Stage 2 model training."""
    parser = argparse.ArgumentParser(description="Train Stage 2 models and register champion in MLflow.")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    with args.params.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params.get("data", {})
    train_path = Path(data_cfg.get("train_path", "data/raw/train.csv"))
    findings_path = Path(data_cfg.get("findings_path", "reports/findings.yaml"))

    if not train_path.exists():
        raise FileNotFoundError(
            f"Missing {train_path}. Place the original train.csv in {train_path} before training."
        )

    findings = None
    if params.get("cleaning", {}).get("use_findings", True) and findings_path.exists():
        with findings_path.open("r", encoding="utf-8") as f:
            findings = yaml.safe_load(f)

    data_sha256 = compute_sha256(train_path)
    train_df = pd.read_csv(train_path)

    summary = train_and_select(train_df=train_df, params=params, data_sha256=data_sha256, findings=findings)
    update_findings_tracking(findings_path, summary)

    print("Training complete:")
    for r in summary["runs"]:
        print(f"  - {r['model_name']}: val_mae={r['val_mae']:.4f} (run_id={r['run_id']})")
    print(
        f"Champion: {summary['best_model_name']} v{summary['champion_version']} "
        f"saved to {summary['model_path']}"
    )


if __name__ == "__main__":
    main()
