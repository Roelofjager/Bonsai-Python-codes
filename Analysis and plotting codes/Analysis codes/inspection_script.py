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

FILE_PATTERN = os.getenv("H5_INVENTORY_FILE_PATTERN", "*.h5")

SAVE_CSV = True
OUTPUT_CSV = Path(
    os.getenv(
        "H5_INVENTORY_OUTPUT_CSV",
        DATA_DIR / "h5_latest_code_inventory.csv"
    )
)


# ============================================================
# HELPERS
# ============================================================

def decode_array(arr):
    out = []
    for x in arr:
        if isinstance(x, bytes):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return np.array(out)


def dataset_exists(h5, path):
    return path in h5


def get_len(h5, path):
    if path in h5:
        return len(h5[path])
    return 0


def get_attr(h5, group, attr, default=None):
    try:
        return h5[group].attrs.get(attr, default)
    except Exception:
        return default


def unique_counts(values):
    if len(values) == 0:
        return {}
    vals, counts = np.unique(values, return_counts=True)
    return dict(zip(vals.astype(str), counts.astype(int)))


def estimate_duration_from_iso(timestamps):
    if len(timestamps) < 2:
        return np.nan

    try:
        t0 = datetime.fromisoformat(str(timestamps[0]))
        t1 = datetime.fromisoformat(str(timestamps[-1]))
        return (t1 - t0).total_seconds()
    except Exception:
        return np.nan


def inspect_file(fp):
    row = {
        "file": fp.name,
        "path": str(fp),
        "file_size_MB": fp.stat().st_size / 1e6,
        "mode_guess": "unknown",
        "duration_s": np.nan,
        "n_trials": 0,
        "n_trial_ends": 0,
        "n_success": 0,
        "n_timeout": 0,
        "n_motor_steps": 0,
        "n_motor_positions": 0,
        "motor_min": np.nan,
        "motor_max": np.nan,
        "n_rewards_logged": 0,
        "n_licks_logged": 0,
        "has_camera": False,
        "n_camera_frames": 0,
        "has_neural_raw": False,
        "n_neural_buffers": 0,
        "has_firing_rate": False,
        "n_firing_rate_samples": 0,
        "has_spike_threshold": False,
        "n_spike_crossings": 0,
        "has_ttl_raw": False,
        "has_latest_bmi_viz": False,
        "has_latest_re_trial": False,
        "groups": "",
    }

    with h5py.File(fp, "r") as h5:
        row["groups"] = ", ".join(list(h5.keys()))

        # -----------------------------
        # Guess recording mode
        # -----------------------------
        control_mode = get_attr(h5, "meta", "control_mode", "")
        script = get_attr(h5, "meta", "script", "")

        if "BMI" in str(script) or "BMI" in str(control_mode) or "viz" in h5:
            row["mode_guess"] = "BMI"
        elif "ROTARY" in str(control_mode) or "trial" in h5:
            row["mode_guess"] = "RE"

        # -----------------------------
        # Duration estimate
        # -----------------------------
        if dataset_exists(h5, "viz/timestamps"):
            ts = decode_array(h5["viz/timestamps"][:])
            row["duration_s"] = estimate_duration_from_iso(ts)
            row["has_latest_bmi_viz"] = True

        elif dataset_exists(h5, "trial/t"):
            ts = decode_array(h5["trial/t"][:])
            row["duration_s"] = estimate_duration_from_iso(ts)
            row["has_latest_re_trial"] = True

        elif dataset_exists(h5, "timestamps"):
            ts = decode_array(h5["timestamps"][:])
            row["duration_s"] = estimate_duration_from_iso(ts)

        # -----------------------------
        # Trial info
        # -----------------------------
        if dataset_exists(h5, "trial/end_reason"):
            reasons = decode_array(h5["trial/end_reason"][:])
            row["n_trial_ends"] = len(reasons)
            row["n_success"] = int(np.sum(np.char.find(reasons.astype(str), "SUCCESS") >= 0))
            row["n_timeout"] = int(np.sum(reasons.astype(str) == "TIMEOUT"))

        if dataset_exists(h5, "viz/trial_counter"):
            row["n_trials"] = int(np.nanmax(h5["viz/trial_counter"][:]))
        elif dataset_exists(h5, "trial/counter"):
            row["n_trials"] = int(np.nanmax(h5["trial/counter"][:]))
        elif dataset_exists(h5, "trial/end_counter"):
            row["n_trials"] = int(np.nanmax(h5["trial/end_counter"][:]))

        # -----------------------------
        # Motor info
        # -----------------------------
        row["n_motor_steps"] = get_len(h5, "motor/step_t")

        if dataset_exists(h5, "motor/pos"):
            pos = h5["motor/pos"][:]
            row["n_motor_positions"] = len(pos)
            if len(pos):
                row["motor_min"] = int(np.min(pos))
                row["motor_max"] = int(np.max(pos))

        elif dataset_exists(h5, "viz/motor_pos"):
            pos = h5["viz/motor_pos"][:]
            row["n_motor_positions"] = len(pos)
            if len(pos):
                row["motor_min"] = int(np.min(pos))
                row["motor_max"] = int(np.max(pos))

        elif dataset_exists(h5, "motor/sampled_position"):
            pos = h5["motor/sampled_position"][:]
            row["n_motor_positions"] = len(pos)
            if len(pos):
                row["motor_min"] = int(np.min(pos))
                row["motor_max"] = int(np.max(pos))

        # -----------------------------
        # Reward and lick logs
        # -----------------------------
        if dataset_exists(h5, "viz/reward_delivered"):
            row["n_rewards_logged"] = int(np.sum(h5["viz/reward_delivered"][:]))

        elif dataset_exists(h5, "trial/reward_delivered"):
            row["n_rewards_logged"] = int(np.sum(h5["trial/reward_delivered"][:]))

        if dataset_exists(h5, "viz/lick_detected"):
            row["n_licks_logged"] = int(np.sum(h5["viz/lick_detected"][:]))

        elif dataset_exists(h5, "trial/lick_detected"):
            row["n_licks_logged"] = int(np.sum(h5["trial/lick_detected"][:]))

        # -----------------------------
        # Camera
        # -----------------------------
        if "camera" in h5:
            row["has_camera"] = True
            row["n_camera_frames"] = get_len(h5, "camera/frame_number")

        # -----------------------------
        # Neural
        # -----------------------------
        if dataset_exists(h5, "neural/raw_buffers"):
            row["has_neural_raw"] = True
            row["n_neural_buffers"] = get_len(h5, "neural/raw_buffers")

        if dataset_exists(h5, "firing_rate"):
            row["has_firing_rate"] = True
            row["n_firing_rate_samples"] = get_len(h5, "firing_rate")

        if dataset_exists(h5, "neural/spike_threshold"):
            row["has_spike_threshold"] = True

        if dataset_exists(h5, "neural/spike_crossing_sample"):
            row["n_spike_crossings"] = get_len(h5, "neural/spike_crossing_sample")

        # -----------------------------
        # TTL raw data
        # -----------------------------
        if dataset_exists(h5, "ttl/data") or dataset_exists(h5, "bonsai/ttl_data"):
            row["has_ttl_raw"] = True

    return row


# ============================================================
# MAIN
# ============================================================

def main():
    files = sorted(DATA_DIR.glob(FILE_PATTERN))

    if not files:
        print(f"[ERROR] No HDF5 files found in: {DATA_DIR}")
        return

    rows = []

    for fp in files:
        try:
            print(f"[INFO] Inspecting {fp.name}")
            rows.append(inspect_file(fp))
        except Exception as e:
            print(f"[WARNING] Could not inspect {fp.name}: {e}")

    df = pd.DataFrame(rows)

    # Useful sorting: latest large/useful datasets near the top
    df = df.sort_values(
        by=["has_latest_bmi_viz", "has_neural_raw", "n_trials", "duration_s"],
        ascending=[False, False, False, False]
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    print("\n================ HDF5 RECORDING INVENTORY ================\n")
    print(df)

    if SAVE_CSV:
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"\n[INFO] Saved inventory to:\n{OUTPUT_CSV}")


if __name__ == "__main__":
    main()