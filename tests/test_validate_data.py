"""Unit tests for Stage 1 data validation checks using small in-memory fixtures."""

import pandas as pd

from mp011.validate_data import (
    analyze_data_issues,
    check_duplicate_rows,
    check_leaking_column,
    check_sentinel_value,
    check_spelling_variants,
    check_stuck_sensor,
    check_target_typos,
    check_unit_mixup,
)


def _sample_clean_df(n: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "record_id": [f"R{i:04d}" for i in range(n)],
            "date": dates,
            "hour": [8 + (i % 10) for i in range(n)],
            "nearby_offices": [20 + (i % 5) * 3 for i in range(n)],
            "temp_c": [25.0 + (i % 7) for i in range(n)],
            "rain_mm": [float(i % 4) for i in range(n)],
            "feeder_buses": [10 + (i % 6) for i in range(n)],
            "ticket_price_rs": [30 + (i % 3) * 5 for i in range(n)],
            "day_type": ["weekday", "weekend", "holiday"] * (n // 3),
            "line": [["Red Line", "Blue Line", "Yellow Line"][(i // 3) % 3] for i in range(n)],
            "entries_per_hour": [400 + i * 5 for i in range(n)],
        }
    )


def test_clean_data_reports_no_issues() -> None:
    df = _sample_clean_df()
    holdout = df.drop(columns=["entries_per_hour"])
    issues = analyze_data_issues(df, later_df=df, holdout_df=holdout)
    assert all(not section["present"] for section in issues.values())


def test_detects_leaking_column() -> None:
    df = _sample_clean_df()
    holdout = df.drop(columns=["entries_per_hour"])
    df["gate_count_end_of_hour"] = df["entries_per_hour"] + 1
    res = check_leaking_column(df, holdout_df=holdout)
    assert res == {"present": True, "column": "gate_count_end_of_hour"}


def test_detects_sentinel_and_target_typos_and_spelling() -> None:
    df = _sample_clean_df()
    later = _sample_clean_df(9)
    df.loc[0:5, "feeder_buses"] = 999
    df.loc[0:1, "entries_per_hour"] = 50000
    df.loc[0, "day_type"] = "Weekday "
    df.loc[1, "day_type"] = "WEEKEND."
    df.loc[2, "day_type"] = "hol."
    df.loc[3, "day_type"] = "wee."

    assert check_sentinel_value(df) == {
        "present": True,
        "column": "feeder_buses",
        "value": 999,
        "count": 6,
    }
    assert check_target_typos(df) == {"present": True, "count": 2}
    assert check_spelling_variants(df, later_df=later) == {
        "present": True,
        "column": "day_type",
        "true_levels": 3,
    }


def test_detects_duplicates_unit_mixup_and_stuck_sensor() -> None:
    df = _sample_clean_df(30)
    # Duplicate 2 rows
    df_dup = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)
    assert check_duplicate_rows(df_dup) == {"present": True, "count": 2}

    # Unit mixup: Red Line temp_c multiplied by 100
    df_unit = df.copy()
    df_unit.loc[df_unit["line"] == "Red Line", "temp_c"] *= 100
    assert check_unit_mixup(df_unit) == {
        "present": True,
        "column": "temp_c",
        "group_value": "Red Line",
        "factor": 100,
    }

    # Stuck sensor: temp_c constant for 22 consecutive rows spanning > 7 days
    df_stuck = df.copy()
    df_stuck.loc[2:23, "temp_c"] = 22.5
    res_stuck = check_stuck_sensor(df_stuck)
    assert res_stuck["present"] is True
    assert res_stuck["column"] == "temp_c"
    assert res_stuck["start_date"] == df_stuck.loc[2, "date"]
    assert res_stuck["end_date"] == df_stuck.loc[23, "date"]
