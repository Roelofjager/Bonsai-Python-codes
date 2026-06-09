"""
Build closed-loop BMI performance tables from BMI HDF5 recordings.

This script creates:
1. runtime_table.csv
2. trial_table.csv
3. motor_table.csv
4. summary.csv
5. bmi_motor_goal_table.csv
6. bmi_trial_goal_table.csv
7. bmi_decoder_command_step_table.csv
8. bmi_decoder_conversion_table.csv
9. bmi_performance_summary.csv

Important:
- During ACTIVE BMI control, target_pos represents the current one-step command target
  updated by the decoder. The trial success goal remains position 0.
- For the StopAtZero task, functional target-directed movement should be recomputed
  relative to the true task goal at position 0.
- Random-baseline and z-score analyses are not included here. They should stay in
  the separate censored random-baseline analysis script.
"""

import os
from pathlib import Path
import h5py
import numpy as np
import pandas as pd


# ============================================================
# USER SETTINGS
# ============================================================

DATA_DIR = Path(os.getenv("LA_RESULTS_PATH", "./data/la_results"))

FILE_PATH = DATA_DIR / os.getenv("BMI_PERFORMANCE_H5_FILE", "example_recording.h5")

PROCESS_ALL_H5_IN_FOLDER = False
INPUT_DIR = Path(os.getenv("BMI_PERFORMANCE_INPUT_DIR", DATA_DIR))

OUTPUT_DIR = Path(
    os.getenv(
        "BMI_PERFORMANCE_OUTPUT_DIR",
        DATA_DIR / "bmi_performance_tables"
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_OUTPUTS = True

TASK_GOAL_POS = 0
ACTIVE_STATE_NAME = "ACTIVE"

# Matching window for command-to-step matching.
# The previous synchronization analysis showed median command-to-step latency
# around 173 ms, so 1 s is conservative.
COMMAND_STEP_MATCH_WINDOW_S = 1.0


# ============================================================
# BASIC HELPERS
# ============================================================

def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def exists(h5, path):
    return path in h5


def parse_time_series(arr):
    return pd.to_datetime(read_str_array(arr), errors="coerce")


def safe_to_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def nearest_runtime_row(t, runtime_df):
    if runtime_df.empty or pd.isna(t):
        return None

    idx = runtime_df["t"].searchsorted(t, side="right") - 1

    if idx < 0 or idx >= len(runtime_df):
        return None

    return runtime_df.iloc[idx]


def direction_label_from_int(x):
    if pd.isna(x):
        return ""
    if int(x) > 0:
        return "F"
    if int(x) < 0:
        return "B"
    return "-"


def direction_int_from_raw(raw_dir):
    if raw_dir in ["F", "1", "+1"]:
        return 1
    if raw_dir in ["B", "-1"]:
        return -1

    try:
        val = int(raw_dir)
        if val > 0:
            return 1
        if val < 0:
            return -1
        return 0
    except Exception:
        return np.nan


def seconds_between(t1, t2):
    if pd.isna(t1) or pd.isna(t2):
        return np.nan
    return (t2 - t1).total_seconds()


# ============================================================
# LOAD RUNTIME TABLE
# ============================================================

def load_runtime_table(h5):
    """
    Creates one row per runtime/viz sample.
    Expected structure: /viz group from BMI HDF5 recordings.
    """

    if not exists(h5, "viz/timestamps"):
        raise ValueError("No /viz/timestamps found. This script expects BMI HDF5 files with /viz logging.")

    df = pd.DataFrame({
        "t": parse_time_series(h5["viz/timestamps"][:]),
        "trial_counter": h5["viz/trial_counter"][:] if exists(h5, "viz/trial_counter") else np.nan,
        "trial_state": read_str_array(h5["viz/trial_state"][:]) if exists(h5, "viz/trial_state") else "",
        "motor_pos": h5["viz/motor_pos"][:] if exists(h5, "viz/motor_pos") else np.nan,
        "target_pos": h5["viz/target_pos"][:] if exists(h5, "viz/target_pos") else np.nan,
        "decision": h5["viz/decision"][:] if exists(h5, "viz/decision") else np.nan,
        "cmd": read_str_array(h5["viz/cmd"][:]) if exists(h5, "viz/cmd") else "",
        "awaiting_step": h5["viz/awaiting_step"][:] if exists(h5, "viz/awaiting_step") else np.nan,
        "awaiting_goto": h5["viz/awaiting_goto"][:] if exists(h5, "viz/awaiting_goto") else np.nan,
        "lick_detected": h5["viz/lick_detected"][:] if exists(h5, "viz/lick_detected") else np.nan,
        "reward_delivered": h5["viz/reward_delivered"][:] if exists(h5, "viz/reward_delivered") else np.nan,
    })

    if exists(h5, "viz/current_raw_buffer_index"):
        df["current_raw_buffer_index"] = h5["viz/current_raw_buffer_index"][:]
    else:
        df["current_raw_buffer_index"] = -1

    if exists(h5, "viz/ema_fr"):
        ema = h5["viz/ema_fr"][:]
        for ch in range(ema.shape[1]):
            df[f"ema_fr_ch{ch}"] = ema[:, ch]

    if exists(h5, "viz/thr_hi"):
        thr = h5["viz/thr_hi"][:]
        for ch in range(thr.shape[1]):
            df[f"thr_hi_ch{ch}"] = thr[:, ch]

    if exists(h5, "viz/thr_lo"):
        thr = h5["viz/thr_lo"][:]
        for ch in range(thr.shape[1]):
            df[f"thr_lo_ch{ch}"] = thr[:, ch]

    df = df.sort_values("t").reset_index(drop=True)

    for col in ["trial_counter", "motor_pos", "target_pos", "decision"]:
        if col in df.columns:
            df[col] = safe_to_numeric(df[col])

    return df


# ============================================================
# LOAD TRIAL END TABLE
# ============================================================

def load_trial_end_table(h5):
    if not exists(h5, "trial/end_t"):
        return pd.DataFrame()

    df = pd.DataFrame({
        "trial_counter": h5["trial/end_counter"][:] if exists(h5, "trial/end_counter") else np.arange(len(h5["trial/end_t"][:])),
        "end_t": parse_time_series(h5["trial/end_t"][:]),
        "end_reason": read_str_array(h5["trial/end_reason"][:]) if exists(h5, "trial/end_reason") else "",
    })

    df["trial_counter"] = safe_to_numeric(df["trial_counter"])
    df["success"] = df["end_reason"].str.contains("SUCCESS", na=False)
    df["timeout"] = df["end_reason"].str.contains("TIMEOUT", na=False)

    return df


# ============================================================
# RECONSTRUCT TRIAL TABLE
# ============================================================

def reconstruct_trials(runtime_df, trial_end_df):
    if runtime_df.empty:
        return pd.DataFrame()

    rows = []

    trial_ids = sorted([
        int(x) for x in pd.unique(runtime_df["trial_counter"])
        if pd.notna(x) and int(x) > 0
    ])

    for tr in trial_ids:
        sub = runtime_df[runtime_df["trial_counter"] == tr].copy()

        if sub.empty:
            continue

        active = sub[sub["trial_state"] == ACTIVE_STATE_NAME].copy()
        positioning = sub[sub["trial_state"] == "POSITIONING"].copy()

        start_t = sub["t"].iloc[0]
        active_start_t = active["t"].iloc[0] if not active.empty else pd.NaT

        end_row = trial_end_df[trial_end_df["trial_counter"] == tr]
        if not end_row.empty:
            end_t = end_row["end_t"].iloc[0]
            end_reason = end_row["end_reason"].iloc[0]
            success = bool(end_row["success"].iloc[0])
            timeout = bool(end_row["timeout"].iloc[0])
        else:
            end_t = sub["t"].iloc[-1]
            end_reason = ""
            success = False
            timeout = False

        duration_s = seconds_between(start_t, end_t)
        active_duration_s = seconds_between(active_start_t, end_t)

        start_pos = (
            sub["motor_pos"].dropna().iloc[0]
            if "motor_pos" in sub and len(sub["motor_pos"].dropna())
            else np.nan
        )

        active_start_pos = (
            active["motor_pos"].dropna().iloc[0]
            if "motor_pos" in active and len(active["motor_pos"].dropna())
            else np.nan
        )

        final_pos = (
            sub["motor_pos"].dropna().iloc[-1]
            if "motor_pos" in sub and len(sub["motor_pos"].dropna())
            else np.nan
        )

        active_start_target_pos = (
            active["target_pos"].dropna().iloc[0]
            if "target_pos" in active and len(active["target_pos"].dropna())
            else np.nan
        )

        final_target_pos = (
            sub["target_pos"].dropna().iloc[-1]
            if "target_pos" in sub and len(sub["target_pos"].dropna())
            else np.nan
        )

        n_rewards = int(sub["reward_delivered"].sum()) if "reward_delivered" in sub else 0
        n_licks = int(sub["lick_detected"].sum()) if "lick_detected" in sub else 0

        if "decision" in active:
            n_nonzero_active_decisions = int(np.sum(active["decision"].fillna(0).values != 0))
        else:
            n_nonzero_active_decisions = 0

        rows.append({
            "trial_counter": tr,
            "start_t": start_t,
            "active_start_t": active_start_t,
            "end_t": end_t,
            "duration_s": duration_s,
            "active_duration_s": active_duration_s,
            "end_reason": end_reason,
            "success": success,
            "timeout": timeout,
            "start_pos": start_pos,
            "active_start_pos": active_start_pos,
            "final_pos": final_pos,
            "active_start_target_pos": active_start_target_pos,
            "final_target_pos": final_target_pos,
            "task_goal_pos": TASK_GOAL_POS,
            "distance_to_goal_at_active_start": abs(active_start_pos - TASK_GOAL_POS) if pd.notna(active_start_pos) else np.nan,
            "distance_to_goal_final": abs(final_pos - TASK_GOAL_POS) if pd.notna(final_pos) else np.nan,
            "n_runtime_samples": len(sub),
            "n_active_samples": len(active),
            "n_positioning_samples": len(positioning),
            "n_rewards_logged_samples": n_rewards,
            "n_lick_logged_samples": n_licks,
            "n_nonzero_active_decision_samples": n_nonzero_active_decisions,
        })

    return pd.DataFrame(rows)


# ============================================================
# LOAD MOTOR TABLE
# ============================================================

def load_motor_table(h5, runtime_df):
    if not exists(h5, "motor/step_t"):
        return pd.DataFrame()

    step_t = parse_time_series(h5["motor/step_t"][:])

    if exists(h5, "motor/step_dir"):
        step_dir_raw = read_str_array(h5["motor/step_dir"][:])
    else:
        step_dir_raw = np.array([""] * len(step_t))

    step_pos = h5["motor/step_pos"][:] if exists(h5, "motor/step_pos") else np.full(len(step_t), np.nan)

    if exists(h5, "motor/step_src"):
        step_src = read_str_array(h5["motor/step_src"][:])
    else:
        step_src = np.array([""] * len(step_t))

    rows = []

    for i in range(len(step_t)):
        t = step_t[i]
        row_runtime = nearest_runtime_row(t, runtime_df)

        if row_runtime is not None:
            trial_counter = row_runtime["trial_counter"]
            trial_state = row_runtime["trial_state"]
            motor_pos_before = row_runtime["motor_pos"]
            dynamic_target_pos = row_runtime["target_pos"]
            decision = row_runtime["decision"]
            cmd = row_runtime["cmd"]
        else:
            trial_counter = np.nan
            trial_state = ""
            motor_pos_before = np.nan
            dynamic_target_pos = np.nan
            decision = np.nan
            cmd = ""

        raw_dir = step_dir_raw[i]
        step_dir = direction_int_from_raw(raw_dir)
        pos_after = step_pos[i]

        if pd.notna(dynamic_target_pos) and pd.notna(motor_pos_before) and pd.notna(pos_after):
            distance_dynamic_before = abs(dynamic_target_pos - motor_pos_before)
            distance_dynamic_after = abs(dynamic_target_pos - pos_after)
            toward_dynamic_target = distance_dynamic_after < distance_dynamic_before
            away_dynamic_target = distance_dynamic_after > distance_dynamic_before
        else:
            distance_dynamic_before = np.nan
            distance_dynamic_after = np.nan
            toward_dynamic_target = False
            away_dynamic_target = False

        if pd.notna(motor_pos_before) and pd.notna(pos_after):
            distance_goal_before = abs(motor_pos_before - TASK_GOAL_POS)
            distance_goal_after = abs(pos_after - TASK_GOAL_POS)
            toward_goal = distance_goal_after < distance_goal_before
            away_goal = distance_goal_after > distance_goal_before
            neutral_goal = distance_goal_after == distance_goal_before
        else:
            distance_goal_before = np.nan
            distance_goal_after = np.nan
            toward_goal = False
            away_goal = False
            neutral_goal = False

        rows.append({
            "movement_index": i,
            "t": t,
            "trial_counter": trial_counter,
            "trial_state": trial_state,
            "step_dir_raw": raw_dir,
            "step_dir": step_dir,
            "step_dir_label": direction_label_from_int(step_dir),
            "step_pos": pos_after,
            "step_src": step_src[i],
            "motor_pos_before_est": motor_pos_before,
            "dynamic_target_pos": dynamic_target_pos,
            "decision_at_step": decision,
            "cmd_at_step": cmd,

            "distance_dynamic_before": distance_dynamic_before,
            "distance_dynamic_after": distance_dynamic_after,
            "toward_dynamic_target": toward_dynamic_target,
            "away_dynamic_target": away_dynamic_target,

            "task_goal_pos": TASK_GOAL_POS,
            "distance_goal_before": distance_goal_before,
            "distance_goal_after": distance_goal_after,
            "toward_goal": toward_goal,
            "away_goal": away_goal,
            "neutral_goal": neutral_goal,
            "delta_distance_to_goal": (
                distance_goal_after - distance_goal_before
                if pd.notna(distance_goal_before) and pd.notna(distance_goal_after)
                else np.nan
            ),
        })

    df = pd.DataFrame(rows)

    for col in ["trial_counter", "step_dir", "step_pos", "motor_pos_before_est"]:
        if col in df.columns:
            df[col] = safe_to_numeric(df[col])

    return df


# ============================================================
# ADD GOAL MOVEMENT METRICS TO TRIAL TABLE
# ============================================================

def add_trial_goal_movement_metrics(trial_df, motor_df):
    if trial_df.empty:
        return trial_df

    trial_df = trial_df.copy()
    metrics = []

    for tr in trial_df["trial_counter"]:
        sub = motor_df[motor_df["trial_counter"] == tr].copy()
        active_sub = sub[sub["trial_state"] == ACTIVE_STATE_NAME].copy()

        n_movements_total = len(sub)
        n_movements_active = len(active_sub)

        n_toward_goal = int(active_sub["toward_goal"].sum()) if not active_sub.empty else 0
        n_away_goal = int(active_sub["away_goal"].sum()) if not active_sub.empty else 0
        n_neutral_goal = int(active_sub["neutral_goal"].sum()) if not active_sub.empty else 0

        pct_toward_goal = 100 * n_toward_goal / n_movements_active if n_movements_active > 0 else np.nan
        pct_away_goal = 100 * n_away_goal / n_movements_active if n_movements_active > 0 else np.nan
        pct_neutral_goal = 100 * n_neutral_goal / n_movements_active if n_movements_active > 0 else np.nan

        net_goal_progress = (
            active_sub["delta_distance_to_goal"].sum()
            if not active_sub.empty
            else np.nan
        )

        metrics.append({
            "trial_counter": tr,
            "n_movements_total": n_movements_total,
            "n_movements_active": n_movements_active,
            "n_toward_goal_active": n_toward_goal,
            "n_away_goal_active": n_away_goal,
            "n_neutral_goal_active": n_neutral_goal,
            "pct_toward_goal_active": pct_toward_goal,
            "pct_away_goal_active": pct_away_goal,
            "pct_neutral_goal_active": pct_neutral_goal,
            "net_delta_distance_to_goal_active": net_goal_progress,
        })

    metrics_df = pd.DataFrame(metrics)
    return trial_df.merge(metrics_df, on="trial_counter", how="left")


# ============================================================
# DECODER / COMMAND / STEP EVENT TABLE
# ============================================================

def build_decoder_command_step_table(runtime_df, motor_df):
    """
    One row per directional command during ACTIVE BMI periods.
    Matches each command to the next motor-step acknowledgement in the same direction.

    This is better than one row per non-zero decoder sample, because decoder values
    can persist while commands are gated by awaiting_step.
    """

    if runtime_df.empty or motor_df.empty:
        return pd.DataFrame()

    active_runtime = runtime_df[runtime_df["trial_state"] == ACTIVE_STATE_NAME].copy()
    active_motor = motor_df[motor_df["trial_state"] == ACTIVE_STATE_NAME].copy()

    if active_runtime.empty or active_motor.empty:
        return pd.DataFrame()

    cmd_rows = active_runtime[active_runtime["cmd"].isin(["F", "B"])].copy()
    cmd_rows = cmd_rows.sort_values("t").reset_index(drop=True)
    active_motor = active_motor.sort_values("t").reset_index(drop=True)

    rows = []

    for i, cmd_row in cmd_rows.iterrows():
        cmd_t = cmd_row["t"]
        cmd = cmd_row["cmd"]
        expected_dir = 1 if cmd == "F" else -1

        candidates = active_motor[
            (active_motor["t"] >= cmd_t) &
            ((active_motor["t"] - cmd_t).dt.total_seconds() <= COMMAND_STEP_MATCH_WINDOW_S)
        ].copy()

        candidates_dir = candidates[candidates["step_dir"] == expected_dir].copy()

        if not candidates_dir.empty:
            step_row = candidates_dir.iloc[0]
            matched = True
            matched_step_t = step_row["t"]
            matched_step_dir = step_row["step_dir"]
            matched_step_pos = step_row["step_pos"]
            latency_s = seconds_between(cmd_t, matched_step_t)
            direction_match = True
        else:
            matched = False
            matched_step_t = pd.NaT
            matched_step_dir = np.nan
            matched_step_pos = np.nan
            latency_s = np.nan
            direction_match = False

        rows.append({
            "event_index": i,
            "trial_counter": cmd_row["trial_counter"],
            "cmd_t": cmd_t,
            "cmd": cmd,
            "expected_step_dir": expected_dir,
            "decision_at_cmd": cmd_row["decision"],
            "motor_pos_at_cmd": cmd_row["motor_pos"],
            "dynamic_target_pos_at_cmd": cmd_row["target_pos"],
            "task_goal_pos": TASK_GOAL_POS,
            "distance_to_goal_at_cmd": (
                abs(cmd_row["motor_pos"] - TASK_GOAL_POS)
                if pd.notna(cmd_row["motor_pos"])
                else np.nan
            ),
            "matched_step": matched,
            "matched_step_t": matched_step_t,
            "matched_step_dir": matched_step_dir,
            "matched_step_pos": matched_step_pos,
            "command_to_step_latency_s": latency_s,
            "direction_match": direction_match,
        })

    return pd.DataFrame(rows)

def build_decoder_output_conversion_table(runtime_df):
    """
    Classify every non-zero decoder sample during ACTIVE periods.

    This table answers:
    - How many non-zero decoder samples occurred during ACTIVE periods?
    - How many were converted into directional commands?
    - How many were blocked because the motor/Arduino handshake was still busy?
    """

    if runtime_df.empty:
        return pd.DataFrame()

    active = runtime_df[runtime_df["trial_state"] == ACTIVE_STATE_NAME].copy()

    if active.empty:
        return pd.DataFrame()

    active = active.sort_values("t").reset_index(drop=True)

    active["decision_filled"] = active["decision"].fillna(0)
    active["nonzero_decoder"] = active["decision_filled"] != 0

    # Expected command from decoder sign.
    active["expected_cmd_from_decoder"] = "-"
    active.loc[active["decision_filled"] > 0, "expected_cmd_from_decoder"] = "F"
    active.loc[active["decision_filled"] < 0, "expected_cmd_from_decoder"] = "B"

    # Command actually sent in this runtime row.
    active["sent_directional_cmd"] = active["cmd"].isin(["F", "B"])

    # Was the sent command in the expected direction?
    active["cmd_matches_decoder"] = (
        active["sent_directional_cmd"] &
        (active["cmd"] == active["expected_cmd_from_decoder"])
    )

    # Gating status.
    active["awaiting_step_bool"] = active["awaiting_step"].astype(bool)
    active["awaiting_goto_bool"] = active["awaiting_goto"].astype(bool)
    active["actuator_available"] = (
        (~active["awaiting_step_bool"]) &
        (~active["awaiting_goto_bool"])
    )

    # Classification for non-zero decoder samples.
    active["decoder_conversion_class"] = "zero_decoder"

    mask_nonzero = active["nonzero_decoder"]

    active.loc[
        mask_nonzero & active["cmd_matches_decoder"],
        "decoder_conversion_class"
    ] = "converted_to_command"

    active.loc[
        mask_nonzero & (~active["cmd_matches_decoder"]) & active["awaiting_step_bool"],
        "decoder_conversion_class"
    ] = "gated_awaiting_step"

    active.loc[
        mask_nonzero & (~active["cmd_matches_decoder"]) & active["awaiting_goto_bool"],
        "decoder_conversion_class"
    ] = "gated_awaiting_goto"

    active.loc[
        mask_nonzero &
        (~active["cmd_matches_decoder"]) &
        active["actuator_available"],
        "decoder_conversion_class"
    ] = "available_but_no_command"

    cols = [
        "t",
        "trial_counter",
        "trial_state",
        "motor_pos",
        "target_pos",
        "decision",
        "cmd",
        "awaiting_step",
        "awaiting_goto",
        "nonzero_decoder",
        "expected_cmd_from_decoder",
        "sent_directional_cmd",
        "cmd_matches_decoder",
        "actuator_available",
        "decoder_conversion_class",
    ]

    return active[cols].copy()


# ============================================================
# SUMMARIES
# ============================================================

def summarize_basic_tables(runtime_df, trial_df, motor_df):
    summary = {}

    summary["n_runtime_samples"] = len(runtime_df)
    summary["n_trials"] = len(trial_df)

    if not trial_df.empty:
        completed = trial_df[trial_df["end_reason"].fillna("").astype(str) != ""].copy()
        summary["n_completed_trials"] = len(completed)
        summary["n_success"] = int(completed["success"].sum()) if "success" in completed else 0
        summary["n_timeout"] = int(completed["timeout"].sum()) if "timeout" in completed else 0
        summary["success_rate_percent"] = (
            100 * summary["n_success"] / len(completed)
            if len(completed) else np.nan
        )
        summary["mean_trial_duration_s"] = float(completed["duration_s"].mean()) if len(completed) else np.nan
        summary["median_trial_duration_s"] = float(completed["duration_s"].median()) if len(completed) else np.nan
    else:
        summary["n_completed_trials"] = 0
        summary["n_success"] = 0
        summary["n_timeout"] = 0
        summary["success_rate_percent"] = np.nan
        summary["mean_trial_duration_s"] = np.nan
        summary["median_trial_duration_s"] = np.nan

    summary["n_motor_steps"] = len(motor_df)

    if not motor_df.empty:
        active_steps = motor_df[motor_df["trial_state"] == ACTIVE_STATE_NAME]
        summary["n_active_motor_steps"] = len(active_steps)
        summary["pct_toward_goal_active"] = (
            100 * active_steps["toward_goal"].sum() / len(active_steps)
            if len(active_steps) else np.nan
        )
    else:
        summary["n_active_motor_steps"] = 0
        summary["pct_toward_goal_active"] = np.nan

    if not runtime_df.empty and "decision" in runtime_df:
        active_runtime = runtime_df[runtime_df["trial_state"] == ACTIVE_STATE_NAME]
        dec = active_runtime["decision"].fillna(0).values
        summary["n_active_decision_samples"] = len(dec)
        summary["n_nonzero_active_decision_samples"] = int(np.sum(dec != 0))
        summary["pct_nonzero_active_decision_samples"] = (
            100 * np.sum(dec != 0) / len(dec)
            if len(dec) else np.nan
        )

    if not runtime_df.empty:
        summary["runtime_start"] = runtime_df["t"].iloc[0]
        summary["runtime_end"] = runtime_df["t"].iloc[-1]
        summary["runtime_duration_s"] = seconds_between(runtime_df["t"].iloc[0], runtime_df["t"].iloc[-1])

    return pd.DataFrame([summary])


def summarize_performance(runtime_df, trial_df, motor_df, decoder_event_df, recording_id, decoder_conversion_df):
    summary = {}

    summary["recording_id"] = recording_id
    summary["n_runtime_samples"] = len(runtime_df)
    summary["n_trials"] = len(trial_df)

    completed = trial_df[trial_df["end_reason"].fillna("").astype(str) != ""].copy()
    summary["n_completed_trials"] = len(completed)

    if len(completed):
        summary["n_success"] = int(completed["success"].sum())
        summary["n_timeout"] = int(completed["timeout"].sum())
        summary["success_rate_percent"] = 100 * summary["n_success"] / len(completed)
        summary["median_active_duration_s"] = float(completed["active_duration_s"].median())
        summary["mean_active_duration_s"] = float(completed["active_duration_s"].mean())
    else:
        summary["n_success"] = 0
        summary["n_timeout"] = 0
        summary["success_rate_percent"] = np.nan
        summary["median_active_duration_s"] = np.nan
        summary["mean_active_duration_s"] = np.nan

    active_steps = motor_df[motor_df["trial_state"] == ACTIVE_STATE_NAME].copy()
    summary["n_active_motor_steps"] = len(active_steps)

    if len(active_steps):
        summary["n_toward_goal_steps"] = int(active_steps["toward_goal"].sum())
        summary["n_away_goal_steps"] = int(active_steps["away_goal"].sum())
        summary["n_neutral_goal_steps"] = int(active_steps["neutral_goal"].sum())
        summary["pct_toward_goal_steps"] = 100 * summary["n_toward_goal_steps"] / len(active_steps)
        summary["pct_away_goal_steps"] = 100 * summary["n_away_goal_steps"] / len(active_steps)
        summary["pct_neutral_goal_steps"] = 100 * summary["n_neutral_goal_steps"] / len(active_steps)
    else:
        summary["n_toward_goal_steps"] = 0
        summary["n_away_goal_steps"] = 0
        summary["n_neutral_goal_steps"] = 0
        summary["pct_toward_goal_steps"] = np.nan
        summary["pct_away_goal_steps"] = np.nan
        summary["pct_neutral_goal_steps"] = np.nan

    if not decoder_event_df.empty:
        summary["n_directional_command_events"] = len(decoder_event_df)
        summary["n_matched_command_step_events"] = int(decoder_event_df["matched_step"].sum())
        summary["pct_matched_command_step_events"] = 100 * decoder_event_df["matched_step"].sum() / len(decoder_event_df)

        matched = decoder_event_df[decoder_event_df["matched_step"] == True].copy()
        if len(matched):
            summary["pct_direction_match_command_step"] = 100 * matched["direction_match"].sum() / len(matched)
            summary["median_command_to_step_latency_ms"] = float(1000 * matched["command_to_step_latency_s"].median())
        else:
            summary["pct_direction_match_command_step"] = np.nan
            summary["median_command_to_step_latency_ms"] = np.nan
    else:
        summary["n_directional_command_events"] = 0
        summary["n_matched_command_step_events"] = 0
        summary["pct_matched_command_step_events"] = np.nan
        summary["pct_direction_match_command_step"] = np.nan
        summary["median_command_to_step_latency_ms"] = np.nan

    active_runtime = runtime_df[runtime_df["trial_state"] == ACTIVE_STATE_NAME].copy()
    if not active_runtime.empty and "decision" in active_runtime.columns:
        dec = active_runtime["decision"].fillna(0).values
        summary["n_active_decoder_samples"] = len(dec)
        summary["n_nonzero_active_decoder_samples"] = int(np.sum(dec != 0))
        summary["pct_nonzero_active_decoder_samples"] = 100 * np.sum(dec != 0) / len(dec)
    else:
        summary["n_active_decoder_samples"] = 0
        summary["n_nonzero_active_decoder_samples"] = 0
        summary["pct_nonzero_active_decoder_samples"] = np.nan

    if not runtime_df.empty:
        summary["runtime_start"] = runtime_df["t"].iloc[0]
        summary["runtime_end"] = runtime_df["t"].iloc[-1]
        summary["runtime_duration_s"] = seconds_between(runtime_df["t"].iloc[0], runtime_df["t"].iloc[-1])
    
    if not decoder_conversion_df.empty:
        nonzero = decoder_conversion_df[
            decoder_conversion_df["nonzero_decoder"] == True
        ].copy()

        summary["n_nonzero_decoder_samples_conversion_table"] = len(nonzero)

        if len(nonzero):
            n_converted = int((nonzero["decoder_conversion_class"] == "converted_to_command").sum())
            n_gated_step = int((nonzero["decoder_conversion_class"] == "gated_awaiting_step").sum())
            n_gated_goto = int((nonzero["decoder_conversion_class"] == "gated_awaiting_goto").sum())
            n_available_no_cmd = int((nonzero["decoder_conversion_class"] == "available_but_no_command").sum())

            summary["n_nonzero_converted_to_command"] = n_converted
            summary["n_nonzero_gated_awaiting_step"] = n_gated_step
            summary["n_nonzero_gated_awaiting_goto"] = n_gated_goto
            summary["n_nonzero_available_but_no_command"] = n_available_no_cmd

            summary["pct_nonzero_converted_to_command"] = 100 * n_converted / len(nonzero)
            summary["pct_nonzero_gated_awaiting_step"] = 100 * n_gated_step / len(nonzero)
            summary["pct_nonzero_gated_awaiting_goto"] = 100 * n_gated_goto / len(nonzero)
            summary["pct_nonzero_available_but_no_command"] = 100 * n_available_no_cmd / len(nonzero)
    else:
        summary["n_nonzero_decoder_samples_conversion_table"] = 0
        summary["n_nonzero_converted_to_command"] = 0
        summary["n_nonzero_gated_awaiting_step"] = 0
        summary["n_nonzero_gated_awaiting_goto"] = 0
        summary["n_nonzero_available_but_no_command"] = 0

        summary["pct_nonzero_converted_to_command"] = np.nan
        summary["pct_nonzero_gated_awaiting_step"] = np.nan
        summary["pct_nonzero_gated_awaiting_goto"] = np.nan
        summary["pct_nonzero_available_but_no_command"] = np.nan

    return pd.DataFrame([summary])


# ============================================================
# SAVE
# ============================================================

def save_tables(
    output_dir,
    base,
    runtime_df,
    trial_df,
    motor_df,
    summary_df,
    decoder_event_df,
    performance_summary_df,
    decoder_conversion_df,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "runtime": output_dir / f"{base}_runtime_table.csv",
        "trial": output_dir / f"{base}_trial_table.csv",
        "motor": output_dir / f"{base}_motor_table.csv",
        "summary": output_dir / f"{base}_summary.csv",
        "motor_goal": output_dir / f"{base}_bmi_motor_goal_table.csv",
        "trial_goal": output_dir / f"{base}_bmi_trial_goal_table.csv",
        "decoder_command_step": output_dir / f"{base}_bmi_decoder_command_step_table.csv",
        "performance_summary": output_dir / f"{base}_bmi_performance_summary.csv",
        "decoder_conversion": output_dir / f"{base}_bmi_decoder_conversion_table.csv",
    }

    runtime_df.to_csv(paths["runtime"], index=False)
    trial_df.to_csv(paths["trial"], index=False)
    motor_df.to_csv(paths["motor"], index=False)
    summary_df.to_csv(paths["summary"], index=False)

    # These are saved separately for clarity, even though motor_df/trial_df already
    # contain the goal-based columns.
    motor_df.to_csv(paths["motor_goal"], index=False)
    trial_df.to_csv(paths["trial_goal"], index=False)

    decoder_event_df.to_csv(paths["decoder_command_step"], index=False)
    performance_summary_df.to_csv(paths["performance_summary"], index=False)
    decoder_conversion_df.to_csv(paths["decoder_conversion"], index=False)
    print("\n[INFO] Saved:")
    for p in paths.values():
        print(p)


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_one_file(file_path, output_dir):
    print("\n" + "=" * 100)
    print(f"[INFO] Processing:\n{file_path}")
    print("=" * 100)

    with h5py.File(file_path, "r") as h5:
        runtime_df = load_runtime_table(h5)
        trial_end_df = load_trial_end_table(h5)
        trial_df = reconstruct_trials(runtime_df, trial_end_df)
        motor_df = load_motor_table(h5, runtime_df)

    trial_df = add_trial_goal_movement_metrics(trial_df, motor_df)
    decoder_event_df = build_decoder_command_step_table(runtime_df, motor_df)
    decoder_conversion_df = build_decoder_output_conversion_table(runtime_df)

    summary_df = summarize_basic_tables(runtime_df, trial_df, motor_df)

    performance_summary_df = summarize_performance(
        runtime_df=runtime_df,
        trial_df=trial_df,
        motor_df=motor_df,
        decoder_event_df=decoder_event_df,
        recording_id=file_path.stem,
        decoder_conversion_df=decoder_conversion_df,
    )

    print("\n================ BMI PERFORMANCE SUMMARY ================\n")
    print(performance_summary_df.T)

    print("\n================ TRIAL TABLE HEAD ================\n")
    print(trial_df.head())

    print("\n================ MOTOR TABLE HEAD ================\n")
    print(motor_df.head())

    print("\n================ DECODER COMMAND STEP TABLE HEAD ================\n")
    print(decoder_event_df.head())

    print("\n================ DECODER CONVERSION TABLE HEAD ================\n")
    print(decoder_conversion_df.head())

    if SAVE_OUTPUTS:
        save_tables(
            output_dir=output_dir,
            base=file_path.stem,
            runtime_df=runtime_df,
            trial_df=trial_df,
            motor_df=motor_df,
            summary_df=summary_df,
            decoder_event_df=decoder_event_df,
            performance_summary_df=performance_summary_df,
            decoder_conversion_df=decoder_conversion_df,
        )

    return {
        "runtime": runtime_df,
        "trial": trial_df,
        "motor": motor_df,
        "decoder_event": decoder_event_df,
        "performance_summary": performance_summary_df,
        "decoder_conversion": decoder_conversion_df,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    if PROCESS_ALL_H5_IN_FOLDER:
        files = sorted(INPUT_DIR.glob("*.h5"))
        if not files:
            raise FileNotFoundError(f"No .h5 files found in {INPUT_DIR}")
    else:
        files = [FILE_PATH]

    all_summaries = []

    for fp in files:
        result = process_one_file(fp, OUTPUT_DIR)
        all_summaries.append(result["performance_summary"])

    if len(all_summaries) > 0:
        combined_summary = pd.concat(all_summaries, ignore_index=True)
        combined_path = OUTPUT_DIR / "combined_bmi_performance_summary.csv"
        combined_summary.to_csv(combined_path, index=False)
        print(f"\n[INFO] Saved combined summary:\n{combined_path}")


if __name__ == "__main__":
    main()