"""Stage 1 data validation utilities for MP011 (Metro Station Crowd).

Checks the seven data issues described in STUDENT_HANDBOOK.md and PROBLEM.md:
1. leaking_column
2. unit_mixup
3. sentinel_value
4. duplicate_rows
5. stuck_sensor
6. target_typos
7. spelling_variants

This module inspects whatever DataFrames or CSV files are provided without
hardcoding dataset-specific assumptions.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

TARGET_COL = "entries_per_hour"
ID_COL = "record_id"
DATE_COL = "date"
VALID_UNIT_FACTORS = (10, 12, 60, 100, 1000)


def check_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame | None = None,
    target_col: str = TARGET_COL,
    corr_threshold: float = 0.98,
) -> dict[str, Any]:
    """Detect a column that leaks the target (missing in holdout and/or ~1:1 with target)."""
    candidates: list[str] = []
    if holdout_df is not None:
        candidates = [
            col
            for col in train_df.columns
            if col not in holdout_df.columns and col != target_col
        ]
    else:
        candidates = [
            col
            for col in train_df.select_dtypes(include=[np.number]).columns
            if col != target_col
        ]

    best_col = None
    best_corr = -1.0
    if target_col in train_df.columns:
        target_series = pd.to_numeric(train_df[target_col], errors="coerce")
        for col in candidates:
            col_series = pd.to_numeric(train_df[col], errors="coerce")
            valid = target_series.notna() & col_series.notna()
            if valid.sum() < 2:
                continue
            corr = abs(float(target_series[valid].corr(col_series[valid])))
            if not np.isnan(corr) and corr > best_corr:
                best_corr = corr
                best_col = col

    if best_col is not None and (holdout_df is not None or best_corr >= corr_threshold):
        return {"present": True, "column": best_col}
    if holdout_df is not None and len(candidates) == 1:
        return {"present": True, "column": candidates[0]}
    return {"present": False, "column": None}


def check_unit_mixup(
    train_df: pd.DataFrame,
    group_cols: list[str] | None = None,
    numeric_cols: list[str] | None = None,
    tolerance: float = 0.25,
) -> dict[str, Any]:
    """Detect whether one group recorded a numeric column in a different unit."""
    if group_cols is None:
        group_cols = [
            c
            for c in train_df.select_dtypes(include=["object", "category", "string"]).columns
            if c not in {ID_COL, DATE_COL}
        ]
    if numeric_cols is None:
        numeric_cols = [
            c
            for c in train_df.select_dtypes(include=[np.number]).columns
            if c != TARGET_COL
        ]

    for gcol in group_cols:
        if gcol not in train_df.columns:
            continue
        groups = train_df[gcol].dropna().unique()
        if len(groups) < 2:
            continue
        for ncol in numeric_cols:
            if ncol not in train_df.columns:
                continue
            means = train_df.groupby(gcol, dropna=True)[ncol].mean().dropna()
            if len(means) < 2:
                continue
            for grp, grp_mean in means.items():
                others = means.drop(index=grp)
                if (others <= 0).any() or grp_mean <= 0:
                    continue
                # Only flag a single outlier group when the remaining groups are in the same scale
                if len(others) >= 2 and (others.max() / others.min()) > 3.0:
                    continue
                others_mean = float(others.median())
                ratio = grp_mean / others_mean
                inv_ratio = others_mean / grp_mean
                for factor in VALID_UNIT_FACTORS:
                    if abs(ratio - factor) / factor <= tolerance:
                        return {
                            "present": True,
                            "column": ncol,
                            "group_value": str(grp),
                            "factor": int(factor),
                        }
                    if abs(inv_ratio - factor) / factor <= tolerance:
                        return {
                            "present": True,
                            "column": ncol,
                            "group_value": str(grp),
                            "factor": int(factor),
                        }
    return {
        "present": False,
        "column": None,
        "group_value": None,
        "factor": None,
    }


def check_sentinel_value(
    train_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    known_sentinels: tuple[float, ...] = (-9999, -999, -99, -1, 999, 9999),
    min_count: int = 5,
) -> dict[str, Any]:
    """Detect repeated impossible/sentinel placeholder values in numeric feature columns."""
    if numeric_cols is None:
        numeric_cols = [
            c
            for c in train_df.select_dtypes(include=[np.number]).columns
            if c != TARGET_COL
        ]

    best_match: dict[str, Any] | None = None
    for col in numeric_cols:
        if col not in train_df.columns:
            continue
        series = train_df[col].dropna()
        if series.empty:
            continue
        counts = series.value_counts()
        for sentinel in known_sentinels:
            if sentinel in counts.index and int(counts[sentinel]) >= min_count:
                # Check that the sentinel is far from the typical distribution (IQR/median)
                non_sentinel = series[series != sentinel]
                if non_sentinel.empty:
                    continue
                q1, q3 = non_sentinel.quantile([0.25, 0.75])
                iqr = max(float(q3 - q1), 1.0)
                if sentinel < q1 - 3 * iqr or sentinel > q3 + 3 * iqr or sentinel < 0 <= non_sentinel.min():
                    cnt = int(counts[sentinel])
                    if best_match is None or cnt > best_match["count"]:
                        val: int | float = int(sentinel) if float(sentinel).is_integer() else float(sentinel)
                        best_match = {
                            "present": True,
                            "column": col,
                            "value": val,
                            "count": cnt,
                        }

    if best_match is not None:
        return best_match
    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicate_rows(train_df: pd.DataFrame) -> dict[str, Any]:
    """Count extra duplicate rows in the dataset."""
    dup_count = int(train_df.duplicated().sum())
    return {
        "present": dup_count > 0,
        "count": dup_count if dup_count > 0 else 0,
    }


def check_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str = DATE_COL,
    numeric_cols: list[str] | None = None,
    min_run_rows: int = 20,
    min_run_days: int = 7,
) -> dict[str, Any]:
    """Detect a numeric column stuck on the exact same reading across many consecutive days."""
    if date_col not in train_df.columns or train_df.empty:
        return {"present": False, "column": None, "start_date": None, "end_date": None}

    sort_cols = [date_col] + (["hour"] if "hour" in train_df.columns else [])
    df_sorted = train_df.sort_values(sort_cols).reset_index(drop=True)
    dates = pd.to_datetime(df_sorted[date_col], errors="coerce")

    if numeric_cols is None:
        numeric_cols = [
            c
            for c in df_sorted.select_dtypes(include=[np.number]).columns
            if c not in {TARGET_COL, "hour"}
        ]

    best_run: dict[str, Any] | None = None
    best_len = 0

    for col in numeric_cols:
        if col not in df_sorted.columns:
            continue
        vals = df_sorted[col]
        # Group consecutive equal non-null values
        run_id = (vals != vals.shift()).cumsum()
        for _, grp in df_sorted.groupby(run_id):
            if grp[col].isna().all() or len(grp) < min_run_rows:
                continue
            grp_dates = dates.loc[grp.index].dropna()
            if grp_dates.empty:
                continue
            span_days = int((grp_dates.max() - grp_dates.min()).days)
            if span_days >= min_run_days and len(grp) > best_len:
                best_len = len(grp)
                best_run = {
                    "present": True,
                    "column": col,
                    "start_date": grp_dates.min().strftime("%Y-%m-%d"),
                    "end_date": grp_dates.max().strftime("%Y-%m-%d"),
                }

    if best_run is not None:
        return best_run
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(
    train_df: pd.DataFrame,
    target_col: str = TARGET_COL,
    gap_ratio: float = 3.0,
    max_outlier_fraction: float = 0.05,
) -> dict[str, Any]:
    """Detect extreme target typos (e.g., extra trailing zero) separated by a large gap."""
    if target_col not in train_df.columns:
        return {"present": False, "count": None}

    vals = pd.to_numeric(train_df[target_col], errors="coerce").dropna().sort_values().to_numpy()
    if len(vals) < 10:
        return {"present": False, "count": None}

    # Scan from upper half to find a sharp multiplicative jump between consecutive sorted values
    start_idx = max(1, int(len(vals) * (1.0 - max_outlier_fraction)) - 1)
    for idx in range(len(vals) - 1, start_idx - 1, -1):
        low, high = vals[idx - 1], vals[idx]
        if low > 0 and (high / low) >= gap_ratio:
            count = int(len(vals) - idx)
            return {"present": True, "count": count}

    return {"present": False, "count": None}


def _normalize_category(val: Any) -> str:
    """Normalize a category string by lowering, stripping whitespace, and removing punctuation."""
    text = str(val).strip().lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def check_spelling_variants(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame | None = None,
    exclude_cols: tuple[str, ...] = (ID_COL, DATE_COL),
) -> dict[str, Any]:
    """Detect a text column with inconsistent spellings of the same underlying categories."""
    text_cols = [
        c
        for c in train_df.select_dtypes(include=["object", "category", "string"]).columns
        if c not in exclude_cols
    ]

    best_match: dict[str, Any] | None = None
    best_extra = 0

    for col in text_cols:
        raw_vals = train_df[col].dropna().astype(str).unique()
        norm_vals = {_normalize_category(v) for v in raw_vals if _normalize_category(v)}

        if later_df is not None and col in later_df.columns:
            later_raw = later_df[col].dropna().astype(str).unique()
            true_levels = len(later_raw)
            later_norm = {_normalize_category(v) for v in later_raw if _normalize_category(v)}
            extra_variants = len(raw_vals) - true_levels
            # Match if train has more raw spellings than clean later.csv levels
            # and normalized values collapse variants or are prefixes of later.csv levels
            has_collapsed = len(norm_vals) < len(raw_vals)
            all_related = all(
                nv in later_norm or any(ln.startswith(nv) for ln in later_norm)
                for nv in norm_vals
            )
            if extra_variants > 0 and (has_collapsed or all_related) and extra_variants > best_extra:
                best_extra = extra_variants
                best_match = {
                    "present": True,
                    "column": col,
                    "true_levels": true_levels,
                }
        else:
            # Without later.csv, count distinct normalized levels when raw has extra variants
            # Also merge 3+ char abbreviations (from trailing '.') that uniquely prefix a longer level
            canonical = {
                nv
                for nv in norm_vals
                if not any(other != nv and other.startswith(nv) and len(nv) <= 4 for other in norm_vals)
            }
            true_levels = len(canonical)
            extra_variants = len(raw_vals) - true_levels
            if extra_variants > 0 and extra_variants > best_extra:
                best_extra = extra_variants
                best_match = {
                    "present": True,
                    "column": col,
                    "true_levels": true_levels,
                }

    if best_match is not None:
        return best_match
    return {"present": False, "column": None, "true_levels": None}


def analyze_data_issues(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame | None = None,
    holdout_df: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all seven Stage 1 data checks and return a dictionary matching findings.yaml."""
    return {
        "leaking_column": check_leaking_column(train_df, holdout_df=holdout_df),
        "unit_mixup": check_unit_mixup(train_df),
        "sentinel_value": check_sentinel_value(train_df),
        "duplicate_rows": check_duplicate_rows(train_df),
        "stuck_sensor": check_stuck_sensor(train_df),
        "target_typos": check_target_typos(train_df),
        "spelling_variants": check_spelling_variants(train_df, later_df=later_df),
    }


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file safely."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    """CLI entry point to inspect data/raw CSVs and compare against reports/findings.yaml."""
    parser = argparse.ArgumentParser(description="Verify Stage 1 data issues on raw CSVs.")
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--later", type=Path, default=Path("data/raw/later.csv"))
    parser.add_argument("--holdout", type=Path, default=Path("data/raw/holdout_features.csv"))
    parser.add_argument("--findings", type=Path, default=Path("reports/findings.yaml"))
    args = parser.parse_args()

    if not args.train.exists():
        raise FileNotFoundError(
            f"Missing {args.train}. Obtain the original train.csv from your group zip or DVC remote."
        )

    train_df = pd.read_csv(args.train)
    later_df = pd.read_csv(args.later) if args.later.exists() else None
    holdout_df = pd.read_csv(args.holdout) if args.holdout.exists() else None

    computed = analyze_data_issues(train_df, later_df=later_df, holdout_df=holdout_df)
    print("Computed Stage 1 data_issues:")
    print(yaml.safe_dump({"data_issues": computed}, sort_keys=False))

    if args.findings.exists():
        existing = load_yaml(args.findings).get("data_issues", {})
        if existing == computed:
            print("Matches reports/findings.yaml.")
        else:
            print("Differences found compared to reports/findings.yaml:")
            for key, val in computed.items():
                if existing.get(key) != val:
                    print(f"  {key}: findings.yaml={existing.get(key)} vs computed={val}")


if __name__ == "__main__":
    main()
