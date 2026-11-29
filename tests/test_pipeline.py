"""Automated Stage 2 tests using small in-memory fixtures (no raw CSVs required)."""

from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from mp011.predict import load_champion_from_mlflow, load_joblib_model, predict_records
from mp011.preprocess import (
    FORBIDDEN_COLUMNS,
    MODEL_FEATURES,
    build_preprocessor,
    clean_features,
    clean_training_data,
)
from mp011.train import train_and_select
from mp011.monitor import population_stability_index, split_later_by_date


def _make_fixture_df(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "record_id": [f"R{i:04d}" for i in range(n)],
            "date": pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "hour": [7 + (i % 14) for i in range(n)],
            "nearby_offices": rng.integers(5, 80, size=n),
            "temp_c": rng.uniform(15.0, 42.0, size=n).round(1),
            "rain_mm": rng.uniform(0.0, 50.0, size=n).round(1),
            "feeder_buses": rng.integers(2, 35, size=n),
            "ticket_price_rs": rng.integers(10, 60, size=n),
            "day_type": ["weekday", "weekend", "holiday"] * (n // 3),
            "line": [["Red Line", "Blue Line", "Yellow Line"][(i // 3) % 3] for i in range(n)],
            "gate_count_end_of_hour": rng.integers(100, 900, size=n),
            "entries_per_hour": (200 + rng.integers(50, 500, size=n)).astype(float),
        }
    )


def test_preprocessing_removes_leakage_and_cleans_data() -> None:
    with Path("params.yaml").open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    df = _make_fixture_df(30)
    # Inject sentinel, spelling variants, duplicate row, and target typo
    df.loc[0, "feeder_buses"] = 999
    df.loc[1, "day_type"] = "Weekday "
    df.loc[2, "entries_per_hour"] = 50000.0
    df.loc[4, "day_type"] = "hol."
    df.loc[5, "day_type"] = "wee."
    df = pd.concat([df, df.iloc[[3]]], ignore_index=True)

    findings = {
        "data_issues": {
            "sentinel_value": {"present": True, "column": "feeder_buses", "value": 999, "count": 1},
            "target_typos": {"present": True, "count": 1},
            "unit_mixup": {"present": False},
        }
    }

    X, y = clean_training_data(df, config=params, findings=findings)

    assert list(X.columns) == MODEL_FEATURES
    for forbidden in FORBIDDEN_COLUMNS:
        assert forbidden not in X.columns
    assert len(X) == 30  # 1 duplicate removed
    assert pd.isna(X.loc[0, "feeder_buses"])  # sentinel replaced with NaN
    assert X.loc[1, "day_type"] == "weekday"  # spelling normalized
    assert X.loc[4, "day_type"] == "holiday"  # 'hol.' mapped to 'holiday'
    assert X.loc[5, "day_type"] == "weekend"  # 'wee.' mapped to 'weekend'
    assert y.loc[2] == 5000.0  # target typo divided by 10


def test_no_leakage_feature_in_fitted_pipeline() -> None:
    df = _make_fixture_df(30)
    X, y = clean_training_data(df)
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", Ridge())])
    pipe.fit(X, y)

    feature_names = list(pipe.named_steps["preprocessor"].get_feature_names_out())
    for forbidden in FORBIDDEN_COLUMNS:
        assert all(forbidden not in name for name in feature_names)


def test_model_joblib_save_load_and_predict(tmp_path: Path) -> None:
    df = _make_fixture_df(30)
    X, y = clean_training_data(df)
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", Ridge())])
    pipe.fit(X, y)

    model_file = tmp_path / "model.joblib"
    joblib.dump(pipe, model_file)

    loaded = load_joblib_model(model_file)
    single_record = {
        "hour": 9,
        "nearby_offices": 40,
        "temp_c": 28.5,
        "rain_mm": 0.0,
        "feeder_buses": 15,
        "ticket_price_rs": 30,
        "day_type": "Weekday ",
        "line": "Red Line",
        "gate_count_end_of_hour": 9999,  # must be ignored
        "record_id": "R9999",  # must be ignored
    }
    preds = predict_records(loaded, single_record)
    assert len(preds) == 1
    assert isinstance(preds[0], float)
    assert np.isfinite(preds[0])


def test_train_and_select_mlflow_and_registry(tmp_path: Path) -> None:
    with Path("params.yaml").open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    # Keep RF small for fast unit test
    params["models"]["random_forest"]["params"]["n_estimators"] = 10
    params["models"]["hist_gradient_boosting"]["params"]["max_iter"] = 10

    df = _make_fixture_df(30)
    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    model_out = tmp_path / "model.joblib"

    summary = train_and_select(
        train_df=df,
        params=params,
        data_sha256="test_sha256_value",
        findings=None,
        tracking_uri=tracking_uri,
        model_output_path=model_out,
    )

    assert len(summary["runs"]) == 3
    assert model_out.exists()

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(params["mlflow"]["experiment_name"])
    assert exp is not None

    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 3
    for r in runs:
        assert r.data.params.get("data_sha256") == "test_sha256_value"
        assert any("mae" in k.lower() for k in r.data.metrics)

    champion_model = load_champion_from_mlflow(
        registered_model_name=params["mlflow"]["registered_model_name"],
        alias="champion",
        tracking_uri=tracking_uri,
    )
    preds = champion_model.predict(clean_features(df.iloc[:2]))
    assert len(preds) == 2


def test_population_stability_index_is_finite() -> None:
    reference = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    drifted = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])

    assert np.isfinite(population_stability_index(reference, drifted))
    assert population_stability_index(reference, drifted) > 0.0


def test_later_split_uses_date_order_and_70_percent() -> None:
    later = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10"],
            "date": [
                "2026-08-10",
                "2026-07-01",
                "2026-08-01",
                "2026-07-10",
                "2026-08-20",
                "2026-07-20",
                "2026-08-30",
                "2026-07-25",
                "2026-07-15",
                "2026-08-15",
            ],
        }
    )

    first_70, last_30 = split_later_by_date(later)

    assert len(first_70) == 7
    assert len(last_30) == 3
    assert first_70["date"].is_monotonic_increasing
