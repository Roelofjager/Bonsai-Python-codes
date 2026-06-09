"""
Quick sanity checks for behavioural rotary encoder analysis tables.

This script checks whether the constructed CSV tables contain the expected
sessions, trials, motor steps, learning labels, and TTL availability.

Run this before making figures.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import os


# ============================================================
# USER SETTINGS
# ============================================================
TABLE_DIR = Path(
    os.getenv(
        "RE_ANALYSIS_TABLE_DIR",
        "./data/re_analysis/analysis_tables"
    )
)

# ============================================================
# HELPERS
# ============================================================

def load_csv(name):
    path = TABLE_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path)
    print(f"[LOAD] {name}: {len(df)} rows, {len(df.columns)} columns")
    return df


def print_header(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def safe_percent(n, d):
    return 100 * n / d if d else np.nan


# ============================================================
# MAIN
# ============================================================

def main():
    sessions = load_csv("behaviour_sessions.csv")
    trials = load_csv("behaviour_trials.csv")
    steps = load_csv("behaviour_steps.csv")
    runtime = load_csv("behaviour_runtime_ticks.csv")
    ttl_summary = load_csv("behaviour_ttl_summary.csv")

    ttl_events_path = TABLE_DIR / "behaviour_ttl_events.csv"
    if ttl_events_path.exists():
        ttl_events = pd.read_csv(ttl_events_path)
    else:
        ttl_events = pd.DataFrame()

    print_header("SESSION SUMMARY")

    print(f"Number of sessions: {len(sessions)}")
    print(f"Animals: {sorted(sessions['animal_id'].dropna().unique())}")

    if "recording_code" in sessions.columns:
        print(f"Recording codes: {sessions['recording_code'].min()} to {sessions['recording_code'].max()}")

    per_animal = sessions.groupby("animal_id").agg(
        n_sessions=("file_name", "count"),
        n_trials=("n_trials", "sum"),
        n_success=("n_success", "sum"),
        n_timeout=("n_timeout", "sum"),
        n_active_encoder_steps=("n_active_encoder_steps", "sum"),
        median_session_success_rate=("success_rate", "median"),
        median_path_efficiency=("median_path_efficiency", "median"),
    )

    per_animal["overall_success_rate_percent"] = (
        100 * per_animal["n_success"] / per_animal["n_trials"]
    )

    print(per_animal.to_string())

    print_header("TRIAL SUMMARY")

    n_trials = len(trials)
    n_success = int(trials["success"].sum())
    n_timeout = int(trials["timeout"].sum())

    print(f"Total trial rows: {n_trials}")
    print(f"Success trials: {n_success}")
    print(f"Timeout trials: {n_timeout}")
    print(f"Overall success rate: {safe_percent(n_success, n_trials):.1f}%")

    print("\nActive duration by animal:")
    print(
        trials.groupby("animal_id")["active_duration_s"]
        .describe()[["count", "mean", "50%", "min", "max"]]
        .to_string()
    )

    print("\nStart positions:")
    print(
        trials.groupby(["animal_id", "start_position"])
        .size()
        .rename("n_trials")
        .reset_index()
        .to_string(index=False)
    )

    print_header("MOVEMENT SUMMARY")

    valid_steps = steps[steps.get("valid_discrete_step", False) == True].copy()

    print(f"Total motor step rows: {len(steps)}")
    print(f"Valid active encoder step rows: {len(valid_steps)}")

    if len(valid_steps) > 0:
        n_toward = int(valid_steps["toward_target"].sum())
        n_away = int(valid_steps["away_from_target"].sum())
        n_neutral = int(valid_steps["neutral_to_target"].sum())

        print(f"Toward target steps: {n_toward} ({safe_percent(n_toward, len(valid_steps)):.1f}%)")
        print(f"Away from target steps: {n_away} ({safe_percent(n_away, len(valid_steps)):.1f}%)")
        print(f"Neutral steps: {n_neutral} ({safe_percent(n_neutral, len(valid_steps)):.1f}%)")

        print("\nToward-target fraction by animal:")
        print(
            valid_steps.groupby("animal_id")["toward_target"]
            .mean()
            .mul(100)
            .rename("toward_target_percent")
            .to_string()
        )

    print_header("PATH EFFICIENCY SUMMARY")

    pe = trials["path_efficiency"].replace([np.inf, -np.inf], np.nan).dropna()

    print(f"Trials with path efficiency: {len(pe)}")
    if len(pe) > 0:
        print(f"Median path efficiency: {pe.median():.3f}")
        print(f"Mean path efficiency: {pe.mean():.3f}")
        print(f"Range: {pe.min():.3f} to {pe.max():.3f}")

    print("\nPath efficiency by learning period:")
    if "learning_period" in trials.columns:
        print(
            trials.groupby(["animal_id", "learning_period"])["path_efficiency"]
            .median()
            .rename("median_path_efficiency")
            .reset_index()
            .to_string(index=False)
        )

    print_header("TTL SUMMARY")

    if "has_ttl_data" not in ttl_summary.columns:
        print("No TTL summary columns found.")
    else:
        print(
            ttl_summary[[
                "file_name",
                "animal_id",
                "recording_code",
                "has_ttl_data",
                "n_ttl_buffers",
                "n_ttl_events",
                "n_ttl_events_active",
            ]].to_string(index=False)
        )

    print(f"\nTTL event table rows: {len(ttl_events)}")

    if len(ttl_events) > 0 and "trial_state" in ttl_events.columns:
        print("\nTTL events by trial state:")
        print(ttl_events["trial_state"].value_counts(dropna=False).to_string())

    print_header("POTENTIAL WARNINGS")

    if n_trials == 0:
        print("[WARNING] No trials found.")
    if len(valid_steps) == 0:
        print("[WARNING] No valid active encoder steps found.")
    if len(ttl_events) == 0:
        print("[INFO] No TTL events found. This is only a problem if TTL data was expected.")

    missing_success = trials["end_reason"].isna().sum() if "end_reason" in trials.columns else 0
    if missing_success > 0:
        print(f"[WARNING] {missing_success} trials have missing end_reason.")

    impossible_eff = trials[
        (trials["path_efficiency"].notna()) &
        (trials["path_efficiency"] > 1.05)
    ]
    if len(impossible_eff) > 0:
        print(f"[WARNING] {len(impossible_eff)} trials have path_efficiency > 1.05.")
        print("This can happen if start position or step assignment is wrong.")

    print("\nDone.")


if __name__ == "__main__":
    main()