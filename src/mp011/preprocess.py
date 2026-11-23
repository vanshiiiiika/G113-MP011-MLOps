"""Data cleaning and preprocessing pipeline for MP011 (Metro Station Crowd).

Enforces the exact eight prediction features required by PROBLEM.md:
    hour, nearby_offices, temp_c, rain_mm, feeder_buses,
    ticket_price_rs, day_type, line

Removes leakage columns (e.g. gate_count_end_of_hour) and identifiers
(record_id, date), applies data-supported cleaning rules from findings.yaml
and params.yaml, and builds a scikit-learn ColumnTransformer that is fit on
training data only.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: list[str] = [
    "hour",
    "nearby_offices",
    "temp_c",
    "rain_mm",
    "feeder_buses",
    "ticket_price_rs",
]
CATEGORICAL_FEATURES: list[str] = ["day_type", "line"]
MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "entries_per_hour"
FORBIDDEN_COLUMNS: tuple[str, ...] = ("record_id", "date", "gate_count_end_of_hour")


def _normalize_text(val: Any, mapping: dict[str, str] | None = None) -> Any:
    """Normalize whitespace/case/punctuation and map to canonical category if provided."""
    if pd.isna(val):
        return np.nan
    cleaned = re.sub(r"[^a-z0-9\s]", "", str(val).strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if mapping and cleaned in mapping:
        return mapping[cleaned]
    return cleaned


def clean_features(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    findings: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Clean feature columns and return a DataFrame with only the 8 model features.

    Safe to call on both training splits and single-row API prediction payloads.
    """
    cleaning_cfg = (config or {}).get("cleaning", {})
    features_cfg = (config or {}).get("features", {})
    numeric_cols = features_cfg.get("numeric", NUMERIC_FEATURES)
    categorical_cols = features_cfg.get("categorical", CATEGORICAL_FEATURES)
    expected_cols = list(numeric_cols) + list(categorical_cols)

    data_issues = (findings or {}).get("data_issues", {})

    work = df.copy()

    # Apply unit mix-up correction only when verified in findings
    unit_issue = data_issues.get("unit_mixup", {})
    if unit_issue.get("present"):
        col = unit_issue.get("column")
        grp_val = unit_issue.get("group_value")
        factor = unit_issue.get("factor")
        if col in work.columns and factor and "line" in work.columns:
            mask = work["line"].astype(str) == str(grp_val)
            work.loc[mask, col] = pd.to_numeric(work.loc[mask, col], errors="coerce") / float(factor)

    # Replace verified sentinel values with NaN (imputed later on train split only)
    sentinel_issue = data_issues.get("sentinel_value", {})
    if sentinel_issue.get("present"):
        col = sentinel_issue.get("column")
        s_val = sentinel_issue.get("value")
        if col in work.columns and s_val is not None:
            work[col] = pd.to_numeric(work[col], errors="coerce").replace(float(s_val), np.nan)

    # Normalize spelling variants in text columns
    norm_cols = cleaning_cfg.get("normalize_text_columns", categorical_cols)
    canonical_maps = cleaning_cfg.get("canonical_mappings", {})
    for col in norm_cols:
        if col in work.columns:
            col_map = {str(k).lower(): v for k, v in canonical_maps.get(col, {}).items()}
            work[col] = work[col].apply(lambda v: _normalize_text(v, col_map))

    # Drop leakage and identifier columns, and select exact 8 features
    missing = [col for col in expected_cols if col not in work.columns]
    if missing:
        raise ValueError(f"Input data is missing required prediction features: {missing}")

    result = work[expected_cols].copy()
    for col in numeric_cols:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    for col in categorical_cols:
        result[col] = result[col].astype("object")

    return result


def clean_training_data(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    findings: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Clean training DataFrame and return (X, y) with leakage removed."""
    cleaning_cfg = (config or {}).get("cleaning", {})
    target_col = (config or {}).get("features", {}).get("target", TARGET_COLUMN)
    data_issues = (findings or {}).get("data_issues", {})

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in training data.")

    work = df.copy()

    # Drop exact duplicates if configured
    if cleaning_cfg.get("drop_duplicates", True):
        work = work.drop_duplicates().reset_index(drop=True)

    # Coerce target to numeric and drop rows with missing target
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=[target_col]).reset_index(drop=True)

    # Handle target typos only when supported by findings AND verified by a large gap
    typo_issue = data_issues.get("target_typos", {})
    if typo_issue.get("present"):
        gap_ratio = float(cleaning_cfg.get("target_typo_gap_ratio", 3.0))
        factor = float(cleaning_cfg.get("target_typo_factor", 10.0))
        policy = cleaning_cfg.get("target_typo_policy", "divide_by_factor")

        sorted_vals = work[target_col].sort_values().to_numpy()
        threshold = None
        start_idx = max(1, int(len(sorted_vals) * 0.95) - 1)
        for idx in range(len(sorted_vals) - 1, start_idx - 1, -1):
            low, high = sorted_vals[idx - 1], sorted_vals[idx]
            if low > 0 and (high / low) >= gap_ratio:
                threshold = high
                break

        if threshold is not None:
            outlier_mask = work[target_col] >= threshold
            if policy == "drop":
                work = work.loc[~outlier_mask].reset_index(drop=True)
            else:
                work.loc[outlier_mask, target_col] = work.loc[outlier_mask, target_col] / factor

    X = clean_features(work, config=config, findings=findings)
    y = work[target_col].astype(float)
    return X, y


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer fit only on training data."""
    num_cols = numeric_features or NUMERIC_FEATURES
    cat_cols = categorical_features or CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )
