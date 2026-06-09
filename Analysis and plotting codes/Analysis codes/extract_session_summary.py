import os
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime


# ============================================================
# USER SETTINGS
# ============================================================

DATA_DIR = Path(os.getenv("NETWORK_STORAGE_PATH", "./data/network_storage")) / "la_results"
FILE_PATTERN = os.getenv("SESSION_SUMMARY_FILE_PATTERN", "*.h5")

OUTPUT_CSV = Path(os.getenv("SESSION_SUMMARY_OUTPUT_CSV", DATA_DIR / "session_summary.csv"))

# Exclude specific reference or pilot recordings from main thesis analysis
EXCLUDE_IF_FILENAME_CONTAINS = [
    "Chronic",
    "chronic",
    "CHRONIC",
]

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


def safe_len(h5, path):
    return len(h5[path]) if path in h5 else 0


def safe_attr(h5, group, attr, default=np.nan):
    try:
        return h5[group].attrs.get(attr, default)
    except Exception:
        return default


def parse_iso_array(arr):
    times = []
    for x in arr:
        try:
            times.append(datetime.fromisoformat(str(x)))
        except Exception:
            times.append(None)
    return times


def duration_from_iso(arr):
    if len(arr) < 2:
        return np.nan

    times = parse_iso_array(arr)
    valid = [t for t in times if t is not None]

    if len(valid) < 2:
        return np.nan

    return (valid[-1] - valid[0]).total_seconds()


def count_success(reasons):
    if len(reasons) == 0:
        return 0
    return int(np.sum(["SUCCESS" in r for r in reasons]))


def count_timeout(reasons):
    if len(reasons) == 0:
        return 0
    return int(np.sum(["TIMEOUT" in r for r in reasons]))


def get_trial_duration_summary(end_times):
    if len(end_times) < 2:
        return np.nan, np.nan, np.nan

    parsed = parse_iso_array(end_times)
    valid = [t for t in parsed if t is not None]

    if len(valid) < 2:
        return np.nan, np.nan, np.nan

    diffs = np.array([
        (valid[i] - valid[i - 1]).total_seconds()
        for i in range(1, len(valid))
    ])

    return float(np.nanmean(diffs)), float(np.nanmedian(diffs)), float(np.nanstd(diffs))


def get_position_range(h5):
    possible_paths = [
        "viz/motor_pos",
        "motor/pos",
        "motor/sampled_position",
        "trial/pos",
    ]

    for path in possible_paths:
        if exists(h5, path):
            pos = np.asarray(h5[path][:])
            if len(pos) > 0:
                return int(np.nanmin(pos)), int(np.nanmax(pos))

    return np.nan, np.nan


def get_state_info(h5):
    if exists(h5, "viz/trial_state"):
        states = read_str_array(h5["viz/trial_state"][:])
    elif exists(h5, "trial/state"):
        states = read_str_array(h5["trial/state"][:])
    else:
        return "", 0

    unique_states = sorted(set(states))
    n_state_changes = int(np.sum(states[1:] != states[:-1])) if len(states) > 1 else 0

    return ", ".join(unique_states), n_state_changes


def infer_mode(h5, filename):
    script = str(safe_attr(h5, "meta", "script", ""))
    control_mode = str(safe_attr(h5, "meta", "control_mode", ""))

    if exists(h5, "viz/decision") or "BMI" in script or "BMI" in control_mode or "BMI" in filename:
        return "BMI"

    if "ROTARY" in control_mode or "RE" in filename or exists(h5, "trial/state"):
        return "RE"

    return "unknown"


# ============================================================
# CORE EXTRACTION
# ============================================================

def summarize_file(fp):
    row = {
        "file": fp.name,
        "path": str(fp),
        "include_main_analysis": True,
        "mode": "unknown",
        "file_size_MB": fp.stat().st_size / 1e6,

        # metadata
        "script": "",
        "control_mode": "",
        "sample_rate": np.nan,
        "samples_per_buffer": np.nan,
        "selected_channels": "",
        "max_travel": np.nan,
        "success_mode": "",
        "reward_gate_mode": "",

        # duration and trials
        "duration_s": np.nan,
        "duration_min": np.nan,
        "n_trials_max_counter": 0,
        "n_trial_ends": 0,
        "n_success": 0,
        "n_timeout": 0,
        "success_rate_percent": np.nan,
        "mean_inter_trial_end_interval_s": np.nan,
        "median_inter_trial_end_interval_s": np.nan,
        "std_inter_trial_end_interval_s": np.nan,

        # state machine
        "states_present": "",
        "n_state_changes": 0,

        # motor
        "n_motor_steps": 0,
        "n_motor_pos_updates": 0,
        "motor_min": np.nan,
        "motor_max": np.nan,
        "n_limit_events": 0,

        # command/debug
        "n_cmd_entries": 0,
        "n_non_idle_cmd": 0,
        "n_await_entries": 0,

        # reward and lick
        "n_reward_logged_samples": 0,
        "n_lick_logged_samples": 0,
        "has_ttl_raw": False,
        "n_ttl_buffers": 0,

        # camera/sync
        "has_camera": False,
        "n_camera_frames": 0,
        "has_run_start_metadata": False,
        "start_camera_frame": np.nan,

        # neural
        "has_neural_raw": False,
        "n_neural_buffers": 0,
        "has_firing_rate": False,
        "n_firing_rate_samples": 0,
        "has_thresholds": False,
        "n_threshold_samples": 0,
        "n_spike_crossings": 0,

        # BMI specific
        "has_bmi_decision": False,
        "n_decision_samples": 0,
        "n_nonzero_decisions": 0,
    }

    for token in EXCLUDE_IF_FILENAME_CONTAINS:
        if token in fp.name:
            row["include_main_analysis"] = False

    with h5py.File(fp, "r") as h5:
        row["script"] = str(safe_attr(h5, "meta", "script", ""))
        row["control_mode"] = str(safe_attr(h5, "meta", "control_mode", ""))
        row["sample_rate"] = safe_attr(h5, "meta", "sample_rate", np.nan)
        row["samples_per_buffer"] = safe_attr(h5, "meta", "samples_per_buffer", np.nan)
        row["max_travel"] = safe_attr(h5, "meta", "max_travel", np.nan)
        row["success_mode"] = str(safe_attr(h5, "meta", "success_mode", ""))
        row["reward_gate_mode"] = str(safe_attr(h5, "meta", "reward_gate_mode", ""))

        selected_channels = safe_attr(h5, "meta", "selected_channels", "")
        row["selected_channels"] = str(selected_channels)

        row["mode"] = infer_mode(h5, fp.name)

        # --------------------------------------------------------
        # Duration
        # --------------------------------------------------------
        if exists(h5, "viz/timestamps"):
            ts = read_str_array(h5["viz/timestamps"][:])
            row["duration_s"] = duration_from_iso(ts)
        elif exists(h5, "trial/t"):
            ts = read_str_array(h5["trial/t"][:])
            row["duration_s"] = duration_from_iso(ts)
        elif exists(h5, "timestamps"):
            ts = read_str_array(h5["timestamps"][:])
            row["duration_s"] = duration_from_iso(ts)

        if not np.isnan(row["duration_s"]):
            row["duration_min"] = row["duration_s"] / 60.0

        # --------------------------------------------------------
        # Trials
        # --------------------------------------------------------
        if exists(h5, "viz/trial_counter"):
            tc = np.asarray(h5["viz/trial_counter"][:])
            if len(tc) > 0:
                row["n_trials_max_counter"] = int(np.nanmax(tc))

        elif exists(h5, "trial/counter"):
            tc = np.asarray(h5["trial/counter"][:])
            if len(tc) > 0:
                row["n_trials_max_counter"] = int(np.nanmax(tc))

        elif exists(h5, "trial/end_counter"):
            tc = np.asarray(h5["trial/end_counter"][:])
            if len(tc) > 0:
                row["n_trials_max_counter"] = int(np.nanmax(tc))

        if exists(h5, "trial/end_reason"):
            reasons = read_str_array(h5["trial/end_reason"][:])
            row["n_trial_ends"] = len(reasons)
            row["n_success"] = count_success(reasons)
            row["n_timeout"] = count_timeout(reasons)

            if row["n_trial_ends"] > 0:
                row["success_rate_percent"] = 100.0 * row["n_success"] / row["n_trial_ends"]

        if exists(h5, "trial/end_t"):
            end_times = read_str_array(h5["trial/end_t"][:])
            mean_dt, med_dt, std_dt = get_trial_duration_summary(end_times)
            row["mean_inter_trial_end_interval_s"] = mean_dt
            row["median_inter_trial_end_interval_s"] = med_dt
            row["std_inter_trial_end_interval_s"] = std_dt

        # --------------------------------------------------------
        # Trial states
        # --------------------------------------------------------
        states_present, n_state_changes = get_state_info(h5)
        row["states_present"] = states_present
        row["n_state_changes"] = n_state_changes

        # --------------------------------------------------------
        # Motor
        # --------------------------------------------------------
        row["n_motor_steps"] = safe_len(h5, "motor/step_t")
        row["n_limit_events"] = safe_len(h5, "motor/limit_t")

        pos_min, pos_max = get_position_range(h5)
        row["motor_min"] = pos_min
        row["motor_max"] = pos_max

        for path in ["viz/motor_pos", "motor/pos", "motor/sampled_position", "trial/pos"]:
            if exists(h5, path):
                row["n_motor_pos_updates"] = safe_len(h5, path)
                break

        # --------------------------------------------------------
        # Debug / commands
        # --------------------------------------------------------
        if exists(h5, "debug/cmd"):
            cmds = read_str_array(h5["debug/cmd"][:])
            row["n_cmd_entries"] = len(cmds)
            row["n_non_idle_cmd"] = int(np.sum(cmds != "-"))

        elif exists(h5, "viz/cmd"):
            cmds = read_str_array(h5["viz/cmd"][:])
            row["n_cmd_entries"] = len(cmds)
            row["n_non_idle_cmd"] = int(np.sum((cmds != "-") & (cmds != ".") & (cmds != "")))

        row["n_await_entries"] = safe_len(h5, "debug/awaiting_step") or safe_len(h5, "viz/awaiting_step")

        # --------------------------------------------------------
        # Reward / lick
        # --------------------------------------------------------
        if exists(h5, "viz/reward_delivered"):
            row["n_reward_logged_samples"] = int(np.sum(h5["viz/reward_delivered"][:]))
        elif exists(h5, "trial/reward_delivered"):
            row["n_reward_logged_samples"] = int(np.sum(h5["trial/reward_delivered"][:]))

        if exists(h5, "viz/lick_detected"):
            row["n_lick_logged_samples"] = int(np.sum(h5["viz/lick_detected"][:]))
        elif exists(h5, "trial/lick_detected"):
            row["n_lick_logged_samples"] = int(np.sum(h5["trial/lick_detected"][:]))

        if exists(h5, "ttl/data"):
            row["has_ttl_raw"] = True
            row["n_ttl_buffers"] = safe_len(h5, "ttl/data")
        elif exists(h5, "bonsai/ttl_data"):
            row["has_ttl_raw"] = True
            row["n_ttl_buffers"] = safe_len(h5, "bonsai/ttl_data")

        # --------------------------------------------------------
        # Camera / run metadata
        # --------------------------------------------------------
        if exists(h5, "camera/frame_number"):
            row["has_camera"] = True
            row["n_camera_frames"] = safe_len(h5, "camera/frame_number")

        if "run" in h5:
            row["has_run_start_metadata"] = True
            row["start_camera_frame"] = safe_attr(h5, "run", "start_pressed_camera_frame", np.nan)

        # --------------------------------------------------------
        # Neural
        # --------------------------------------------------------
        if exists(h5, "neural/raw_buffers"):
            row["has_neural_raw"] = True
            row["n_neural_buffers"] = safe_len(h5, "neural/raw_buffers")

        if exists(h5, "firing_rate"):
            row["has_firing_rate"] = True
            row["n_firing_rate_samples"] = safe_len(h5, "firing_rate")

        if exists(h5, "thr_hi_hist") and exists(h5, "thr_lo_hist"):
            row["has_thresholds"] = True
            row["n_threshold_samples"] = safe_len(h5, "thr_hi_hist")

        if exists(h5, "neural/spike_threshold"):
            row["has_thresholds"] = True
            row["n_threshold_samples"] = safe_len(h5, "neural/spike_threshold")

        if exists(h5, "neural/spike_crossing_sample"):
            row["n_spike_crossings"] = safe_len(h5, "neural/spike_crossing_sample")

        # --------------------------------------------------------
        # BMI decision
        # --------------------------------------------------------
        if exists(h5, "viz/decision"):
            dec = np.asarray(h5["viz/decision"][:], dtype=float)
            row["has_bmi_decision"] = True
            row["n_decision_samples"] = len(dec)
            row["n_nonzero_decisions"] = int(np.sum(dec != 0))

    return row


# ============================================================
# MAIN
# ============================================================

def main():
    files = sorted(DATA_DIR.glob(FILE_PATTERN))

    if not files:
        print(f"[ERROR] No HDF5 files found in:\n{DATA_DIR}")
        return

    rows = []

    for fp in files:
        try:
            print(f"[INFO] Summarizing {fp.name}")
            rows.append(summarize_file(fp))
        except Exception as e:
            print(f"[WARNING] Failed to summarize {fp.name}: {e}")

    df = pd.DataFrame(rows)

    # Put most useful files on top
    df = df.sort_values(
        by=[
            "include_main_analysis",
            "mode",
            "has_neural_raw",
            "has_bmi_decision",
            "n_trials_max_counter",
            "duration_s",
        ],
        ascending=[False, True, False, False, False, False],
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)

    print("\n================ SESSION SUMMARY ================\n")
    print(df)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[INFO] Saved summary to:\n{OUTPUT_CSV}")


if __name__ == "__main__":
    main()