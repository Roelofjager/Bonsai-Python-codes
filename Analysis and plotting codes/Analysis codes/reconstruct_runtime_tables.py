import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import os


# ============================================================
# USER SETTINGS
# ============================================================

DATA_DIR = Path(os.getenv("LA_RESULTS_PATH", "./data/la_results"))

FILE_PATH = DATA_DIR / os.getenv("RUNTIME_TABLE_H5_FILE", "example_recording.h5")

OUTPUT_DIR = Path(
    os.getenv(
        "RUNTIME_TABLE_OUTPUT_DIR",
        DATA_DIR / "runtime_tables"
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_OUTPUTS = True


# ============================================================
# HELPERS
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


def nearest_trial_counter(t, runtime_df):
    if runtime_df.empty or pd.isna(t):
        return np.nan

    idx = runtime_df["t"].searchsorted(t, side="right") - 1

    if idx < 0 or idx >= len(runtime_df):
        return np.nan

    return runtime_df.iloc[idx]["trial_counter"]


def nearest_runtime_row(t, runtime_df):
    if runtime_df.empty or pd.isna(t):
        return None

    idx = runtime_df["t"].searchsorted(t, side="right") - 1

    if idx < 0 or idx >= len(runtime_df):
        return None

    return runtime_df.iloc[idx]


def get_dataset(h5, path, default=None):
    if path in h5:
        return h5[path][:]
    return default


# ============================================================
# LOAD RUNTIME TABLE
# ============================================================

def load_runtime_table(h5):
    """
    Creates one row per runtime/viz/trial sample.
    For newest BMI files, this is based on /viz.
    For RE files, this falls back to /trial.
    """

    if exists(h5, "viz/timestamps"):
        n = len(h5["viz/timestamps"])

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

        return df.sort_values("t").reset_index(drop=True)

    if exists(h5, "trial/t"):
        df = pd.DataFrame({
            "t": parse_time_series(h5["trial/t"][:]),
            "trial_counter": h5["trial/counter"][:] if exists(h5, "trial/counter") else np.nan,
            "trial_state": read_str_array(h5["trial/state"][:]) if exists(h5, "trial/state") else "",
            "motor_pos": h5["trial/pos"][:] if exists(h5, "trial/pos") else np.nan,
            "start_target": h5["trial/start_target"][:] if exists(h5, "trial/start_target") else np.nan,
            "active_target": h5["trial/active_target"][:] if exists(h5, "trial/active_target") else np.nan,
            "lick_detected": h5["trial/lick_detected"][:] if exists(h5, "trial/lick_detected") else np.nan,
            "reward_delivered": h5["trial/reward_delivered"][:] if exists(h5, "trial/reward_delivered") else np.nan,
        })

        df["target_pos"] = np.where(
            df["trial_state"] == "POSITIONING",
            df["start_target"],
            df["active_target"],
        )

        df["decision"] = np.nan
        df["cmd"] = ""

        return df.sort_values("t").reset_index(drop=True)

    return pd.DataFrame()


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

        active = sub[sub["trial_state"] == "ACTIVE"]
        positioning = sub[sub["trial_state"] == "POSITIONING"]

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

        duration_s = (end_t - start_t).total_seconds() if pd.notna(end_t) and pd.notna(start_t) else np.nan
        active_duration_s = (end_t - active_start_t).total_seconds() if pd.notna(end_t) and pd.notna(active_start_t) else np.nan

        target_pos = (
            sub["target_pos"].dropna().iloc[-1]
            if "target_pos" in sub and len(sub["target_pos"].dropna())
            else np.nan
        )

        pre_positioning_pos = (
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

        n_rewards = int(sub["reward_delivered"].sum()) if "reward_delivered" in sub else 0
        n_licks = int(sub["lick_detected"].sum()) if "lick_detected" in sub else 0

        if "decision" in sub:
            n_nonzero_decisions = int(np.sum(sub["decision"].fillna(0).values != 0))
        else:
            n_nonzero_decisions = 0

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
            "start_pos": pre_positioning_pos,
            "target_pos": target_pos,
            "pre_positioning_pos": pre_positioning_pos,
            "active_start_pos": active_start_pos,
            "final_pos": final_pos,
            "n_runtime_samples": len(sub),
            "n_active_samples": len(active),
            "n_positioning_samples": len(positioning),
            "n_rewards_logged_samples": n_rewards,
            "n_lick_logged_samples": n_licks,
            "n_nonzero_decision_samples": n_nonzero_decisions,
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
            target_pos = row_runtime["target_pos"]
            decision = row_runtime["decision"]
        else:
            trial_counter = np.nan
            trial_state = ""
            motor_pos_before = np.nan
            target_pos = np.nan
            decision = np.nan

        raw_dir = step_dir_raw[i]

        if raw_dir in ["F", "1", "+1"]:
            step_dir = 1
        elif raw_dir in ["B", "-1"]:
            step_dir = -1
        else:
            try:
                step_dir = int(raw_dir)
            except Exception:
                step_dir = np.nan

        pos_after = step_pos[i]

        if pd.notna(target_pos) and pd.notna(motor_pos_before) and pd.notna(pos_after):
            distance_before = abs(target_pos - motor_pos_before)
            distance_after = abs(target_pos - pos_after)
            toward_target = distance_after < distance_before
            away_from_target = distance_after > distance_before
        else:
            distance_before = np.nan
            distance_after = np.nan
            toward_target = False
            away_from_target = False

        rows.append({
            "movement_index": i,
            "t": t,
            "trial_counter": trial_counter,
            "trial_state": trial_state,
            "step_dir_raw": raw_dir,
            "step_dir": step_dir,
            "step_pos": pos_after,
            "step_src": step_src[i],
            "motor_pos_before_est": motor_pos_before,
            "target_pos": target_pos,
            "decision_at_step": decision,
            "distance_before": distance_before,
            "distance_after": distance_after,
            "toward_target": toward_target,
            "away_from_target": away_from_target,
        })

    return pd.DataFrame(rows)


# ============================================================
# ADD MOVEMENT METRICS TO TRIAL TABLE
# ============================================================

def add_trial_movement_metrics(trial_df, motor_df):
    if trial_df.empty or motor_df.empty:
        return trial_df

    trial_df = trial_df.copy()

    metrics = []

    for tr in trial_df["trial_counter"]:
        sub = motor_df[motor_df["trial_counter"] == tr]

        active_sub = sub[sub["trial_state"] == "ACTIVE"]

        n_movements = len(sub)
        n_active_movements = len(active_sub)

        n_toward = int(active_sub["toward_target"].sum()) if not active_sub.empty else 0
        n_away = int(active_sub["away_from_target"].sum()) if not active_sub.empty else 0

        pct_toward = 100 * n_toward / n_active_movements if n_active_movements > 0 else np.nan
        pct_away = 100 * n_away / n_active_movements if n_active_movements > 0 else np.nan

        metrics.append({
            "trial_counter": tr,
            "n_movements_total": n_movements,
            "n_movements_active": n_active_movements,
            "n_toward_target_active": n_toward,
            "n_away_target_active": n_away,
            "pct_toward_target_active": pct_toward,
            "pct_away_target_active": pct_away,
        })

    metrics_df = pd.DataFrame(metrics)

    return trial_df.merge(metrics_df, on="trial_counter", how="left")


# ============================================================
# SESSION SUMMARY FROM TABLES
# ============================================================

def summarize_tables(runtime_df, trial_df, motor_df):
    summary = {}

    summary["n_runtime_samples"] = len(runtime_df)
    summary["n_trials"] = len(trial_df)
    summary["n_success"] = int(trial_df["success"].sum()) if "success" in trial_df else 0
    summary["n_timeout"] = int(trial_df["timeout"].sum()) if "timeout" in trial_df else 0

    summary["success_rate_percent"] = (
        100 * summary["n_success"] / summary["n_trials"]
        if summary["n_trials"] > 0 else np.nan
    )

    summary["mean_trial_duration_s"] = (
        float(trial_df["duration_s"].mean())
        if "duration_s" in trial_df and len(trial_df) else np.nan
    )

    summary["median_trial_duration_s"] = (
        float(trial_df["duration_s"].median())
        if "duration_s" in trial_df and len(trial_df) else np.nan
    )

    summary["n_motor_steps"] = len(motor_df)

    if not motor_df.empty:
        active_steps = motor_df[motor_df["trial_state"] == "ACTIVE"]
        summary["n_active_motor_steps"] = len(active_steps)
        summary["pct_toward_target_active"] = (
            100 * active_steps["toward_target"].sum() / len(active_steps)
            if len(active_steps) else np.nan
        )
    else:
        summary["n_active_motor_steps"] = 0
        summary["pct_toward_target_active"] = np.nan

    if not runtime_df.empty and "decision" in runtime_df:
        dec = runtime_df["decision"].fillna(0).values
        summary["n_decision_samples"] = len(dec)
        summary["n_nonzero_decision_samples"] = int(np.sum(dec != 0))
        summary["pct_nonzero_decision_samples"] = 100 * np.sum(dec != 0) / len(dec) if len(dec) else np.nan

    if not runtime_df.empty:
        summary["runtime_start"] = runtime_df["t"].iloc[0]
        summary["runtime_end"] = runtime_df["t"].iloc[-1]
        summary["runtime_duration_s"] = (
            runtime_df["t"].iloc[-1] - runtime_df["t"].iloc[0]
        ).total_seconds()

    return pd.DataFrame([summary])


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"[INFO] Loading:\n{FILE_PATH}")

    with h5py.File(FILE_PATH, "r") as h5:
        runtime_df = load_runtime_table(h5)
        trial_end_df = load_trial_end_table(h5)
        trial_df = reconstruct_trials(runtime_df, trial_end_df)
        motor_df = load_motor_table(h5, runtime_df)
        trial_df = add_trial_movement_metrics(trial_df, motor_df)
        summary_df = summarize_tables(runtime_df, trial_df, motor_df)

    print("\n================ SESSION SUMMARY ================\n")
    print(summary_df.T)

    print("\n================ TRIAL TABLE HEAD ================\n")
    print(trial_df.head())

    print("\n================ MOTOR TABLE HEAD ================\n")
    print(motor_df.head())

    if SAVE_OUTPUTS:
        base = FILE_PATH.stem

        runtime_path = OUTPUT_DIR / f"{base}_runtime_table.csv"
        trial_path = OUTPUT_DIR / f"{base}_trial_table.csv"
        motor_path = OUTPUT_DIR / f"{base}_motor_table.csv"
        summary_path = OUTPUT_DIR / f"{base}_summary.csv"

        runtime_df.to_csv(runtime_path, index=False)
        trial_df.to_csv(trial_path, index=False)
        motor_df.to_csv(motor_path, index=False)
        summary_df.to_csv(summary_path, index=False)

        print("\n[INFO] Saved:")
        print(runtime_path)
        print(trial_path)
        print(motor_path)
        print(summary_path)


if __name__ == "__main__":
    main()