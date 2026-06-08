"""
Script 1: Censored random baseline analysis across BMI recordings.

This script:
1. Loads one or more HDF5 files per recording.
2. Extracts completed ACTIVE trials.
3. Reads task settings from HDF5 metadata where available.
4. Computes censored time-to-home for each observed trial.
5. Simulates non-directed random movement from each observed starting position.
6. Computes trial-level censored Z-scores relative to the simulated random baseline.
7. Saves one CSV per recording plus combined CSV files.
8. Prints detailed thesis-friendly summaries.

Interpretation:
- Negative Z-score: faster than random baseline.
- Z-score around 0: similar to random baseline.
- Positive Z-score: slower than random baseline.

This is a functional non-directed movement baseline, not proof of intentional BMI control.
"""

from pathlib import Path
import re
import h5py
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from scipy.stats import binomtest


# ============================================================
# USER SETTINGS
# ============================================================

RECORDINGS = [
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_260512_N1_BMI_Block1V2.h5"
        ),
        "animal": "N1",
        "animal_label": "N1 male",
        "recording_label": "N1 Block 1",
        "analysis_group": "main",
    },
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_26056_N1_BLOCK001.h5"
        ),
        "animal": "N1",
        "animal_label": "N1 male",
        "recording_label": "N1 Block 2",
        "analysis_group": "main",
    },
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_260515_N2_BLOCK001.h5"
        ),
        "animal": "N2",
        "animal_label": "N2 female",
        "recording_label": "N2 Block 1",
        "analysis_group": "main",
    },
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_260515_N2_BLOCK002.h5"
        ),
        "animal": "N2",
        "animal_label": "N2 female",
        "recording_label": "N2 Block 2",
        "analysis_group": "main",
    },

    # Reference recording from the example images.
    # These two HDF5 files are combined into one logical recording.
    {
        "file_path": [
            Path(
                r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_ChronicImplant_B1_Mouse_260519_Block1.h5"
            ),
            Path(
                r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_ChronicImplant_B1_Mouse_260519_Block2.h5"
            ),
        ],
        "animal": "B1",
        "animal_label": "B1 naive chronic implant",
        "recording_label": "B1 Naive",
        "analysis_group": "reference",
    },

    # Reference recording from the example images.
    # This duplicates N1 Block 1, but with a separate label for comparison.
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_BMIControl_V2.h5"
        ),
        "animal": "N1",
        "animal_label": "N1 male",
        "recording_label": "N1 Best",
        "analysis_group": "reference",
    },
]

BASE_OUTPUT_DIR = Path(
    r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\bmi_random_baseline_tables"
)

N_SIM_PER_START_POSITION = 10000
RANDOM_SEED = 42

# Movement probabilities for the non-directed random baseline.
# These are deliberately symmetric and easy to explain.
P_LEFT = 0.33
P_STAY = 0.34
P_RIGHT = 0.33

# Used only if metadata does not contain the value.
FALLBACK_MAX_TRIAL_DURATION_S = 45.0
FALLBACK_MOVEMENT_STEP_DURATION_S = 1.0
FALLBACK_MAX_TRAVEL = 10
FALLBACK_POSITION_TOLERANCE = 0.0
FALLBACK_TASK_GOAL_POS = 0

SAVE_OUTPUTS = True


# ============================================================
# BASIC HELPERS
# ============================================================

def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def as_path_list(file_path_or_paths):
    if isinstance(file_path_or_paths, (list, tuple)):
        return list(file_path_or_paths)
    return [file_path_or_paths]


def safe_name(text):
    text = str(text).strip()
    text = re.sub(r"[^\w\-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


def get_attr_from_h5(h5, possible_names, fallback):
    """
    Reads a metadata attribute from /meta.attrs or root attrs.
    Uses fallback if the attribute is not found.
    """
    possible_names_lower = [name.lower() for name in possible_names]

    attr_sources = []

    if "meta" in h5:
        attr_sources.append(h5["meta"].attrs)

    attr_sources.append(h5.attrs)

    for attrs in attr_sources:
        for key in attrs.keys():
            if str(key).lower() in possible_names_lower:
                value = attrs[key]
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                return value

    return fallback


def get_metadata_settings(file_path):
    with h5py.File(file_path, "r") as h5:
        max_travel = get_attr_from_h5(
            h5,
            possible_names=[
                "max_travel",
                "MAX_TRAVEL",
                "travel_range",
                "max_stage_travel",
            ],
            fallback=FALLBACK_MAX_TRAVEL,
        )

        position_tolerance = get_attr_from_h5(
            h5,
            possible_names=[
                "position_tolerance",
                "POSITION_TOLERANCE",
                "position_tolerance_steps",
                "target_tolerance",
            ],
            fallback=FALLBACK_POSITION_TOLERANCE,
        )

        max_trial_duration_s = get_attr_from_h5(
            h5,
            possible_names=[
                "max_trial_duration_s",
                "MAX_TRIAL_DURATION_S",
                "max_trial_duration",
                "trial_duration_s",
                "trial_timeout_s",
            ],
            fallback=FALLBACK_MAX_TRIAL_DURATION_S,
        )

        movement_step_duration_s = get_attr_from_h5(
            h5,
            possible_names=[
                "movement_step_duration_s",
                "MOVEMENT_STEP_DURATION_S",
                "min_step_interval_s",
                "MIN_STEP_INTERVAL_S",
                "step_interval_s",
            ],
            fallback=FALLBACK_MOVEMENT_STEP_DURATION_S,
        )

        task_goal_pos = get_attr_from_h5(
            h5,
            possible_names=[
                "task_goal_pos",
                "TASK_GOAL_POS",
                "goal_pos",
                "home_pos",
                "target_home_pos",
                "stop_at_zero_target",
            ],
            fallback=FALLBACK_TASK_GOAL_POS,
        )

    return {
        "max_travel": int(float(max_travel)),
        "position_tolerance": float(position_tolerance),
        "max_trial_duration_s": float(max_trial_duration_s),
        "movement_step_duration_s": float(movement_step_duration_s),
        "task_goal_pos": int(float(task_goal_pos)),
    }


# ============================================================
# HDF5 LOADING
# ============================================================

def load_h5_results(file_path):
    with h5py.File(file_path, "r") as h5:
        if "viz" not in h5:
            raise KeyError(f"No /viz group found in {file_path}")

        viz = h5["viz"]

        required = ["timestamps", "trial_counter", "trial_state", "motor_pos", "target_pos"]
        missing = [name for name in required if name not in viz]
        if missing:
            raise KeyError(f"Missing /viz datasets in {file_path.name}: {missing}")

        raw = {
            "timestamp": read_str_array(viz["timestamps"]),
            "trial": np.array(viz["trial_counter"]),
            "state": read_str_array(viz["trial_state"]),
            "motor_pos": np.array(viz["motor_pos"]),
            "target_pos": np.array(viz["target_pos"]),
        }

        if "cmd" in viz:
            raw["cmd"] = read_str_array(viz["cmd"])
        else:
            raw["cmd"] = np.array([""] * len(raw["trial"]))

        min_len = min(len(v) for v in raw.values())

        if len(set(len(v) for v in raw.values())) > 1:
            print(f"[WARNING] Unequal /viz lengths in {file_path.name}:")
            for k, v in raw.items():
                print(f"  {k}: {len(v)}")
            print(f"  Truncating all to shortest length: {min_len}")

        raw = {k: v[:min_len] for k, v in raw.items()}
        df = pd.DataFrame(raw)

        if "trial" in h5:
            trial_group = h5["trial"]

            if "end_counter" in trial_group and "end_reason" in trial_group:
                end_df = pd.DataFrame({
                    "trial": np.array(trial_group["end_counter"]),
                    "reason": read_str_array(trial_group["end_reason"]),
                    "end_t": (
                        read_str_array(trial_group["end_t"])
                        if "end_t" in trial_group
                        else np.array([""] * len(trial_group["end_counter"]))
                    ),
                })
            else:
                end_df = pd.DataFrame(columns=["trial", "reason", "end_t"])
        else:
            end_df = pd.DataFrame(columns=["trial", "reason", "end_t"])

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    end_df["end_t"] = pd.to_datetime(end_df["end_t"], errors="coerce")

    df["source_file"] = file_path.name
    end_df["source_file"] = file_path.name

    return df, end_df


def check_metadata_consistency(file_paths):
    settings_list = [get_metadata_settings(fp) for fp in file_paths]

    base = settings_list[0]

    for fp, settings in zip(file_paths[1:], settings_list[1:]):
        for key in base.keys():
            if settings[key] != base[key]:
                print(
                    f"[WARNING] Metadata mismatch for combined recording in {fp.name}: "
                    f"{key}={settings[key]} differs from first file value {base[key]}. "
                    f"Using first file value."
                )

    return base


def load_and_extract_recording(recording_meta):
    file_paths = as_path_list(recording_meta["file_path"])

    for fp in file_paths:
        if not fp.exists:
            pass

    settings = check_metadata_consistency(file_paths)

    all_trials = []
    all_dfs = []

    trial_offset = 0

    for block_idx, file_path in enumerate(file_paths, start=1):
        print(f"[LOAD] {recording_meta['recording_label']} | block {block_idx}: {file_path.name}")

        df, end_df = load_h5_results(file_path)

        trials = extract_actual_trials_censored(
            df=df,
            end_df=end_df,
            position_tolerance=settings["position_tolerance"],
            task_goal_pos=settings["task_goal_pos"],
            max_trial_duration_s=settings["max_trial_duration_s"],
        )

        trials = trials[trials["end_reason"].astype(str).ne("UNKNOWN")].copy()

        if trials.empty:
            print(f"[WARNING] No finished trials found in {file_path.name}")
            continue

        trials["block"] = block_idx
        trials["source_file"] = file_path.name
        trials["original_trial"] = trials["trial"]
        trials["trial"] = trials["trial"] + trial_offset

        trial_offset = int(trials["trial"].max()) + 1

        df["block"] = block_idx
        df["source_file"] = file_path.name

        all_trials.append(trials)
        all_dfs.append(df)

        print(f"       Included finished trials: {len(trials)}")

    if not all_trials:
        raise RuntimeError(f"No finished trials found for {recording_meta['recording_label']}")

    combined_trials = pd.concat(all_trials, ignore_index=True)
    combined_df = pd.concat(all_dfs, ignore_index=True)

    for key, value in recording_meta.items():
        if key != "file_path":
            combined_trials[key] = value
            combined_df[key] = value

    combined_trials["n_files_combined"] = len(file_paths)
    combined_df["n_files_combined"] = len(file_paths)

    for key, value in settings.items():
        combined_trials[key] = value
        combined_df[key] = value

    return combined_df, combined_trials, settings


# ============================================================
# ACTUAL TRIAL EXTRACTION
# ============================================================

def extract_actual_trials_censored(
    df,
    end_df,
    position_tolerance,
    task_goal_pos,
    max_trial_duration_s,
):
    rows = []

    active_df = df[df["state"].astype(str) == "ACTIVE"].copy()

    if active_df.empty:
        return pd.DataFrame()

    ended_trials = set(end_df["trial"].astype(int).values) if len(end_df) > 0 else set()

    for trial, g in active_df.groupby("trial"):
        if int(trial) == 0:
            continue

        g = g.sort_values("timestamp").reset_index(drop=True)

        start_pos = int(g["motor_pos"].iloc[0])
        final_pos = int(g["motor_pos"].iloc[-1])
        n_active_samples = len(g)

        home_mask = np.abs(g["motor_pos"].values - task_goal_pos) <= position_tolerance
        success_from_position = bool(np.any(home_mask))

        if len(end_df) > 0 and int(trial) in ended_trials:
            end_row = end_df.loc[end_df["trial"].astype(int) == int(trial)].iloc[-1]
            end_reason = str(end_row["reason"])
            end_time = end_row["end_t"]
            success_from_log = end_reason.upper().startswith("SUCCESS")
        else:
            end_reason = "UNKNOWN"
            end_time = pd.NaT
            success_from_log = False

        reached_home = success_from_position or success_from_log

        if success_from_position:
            first_home_idx = int(np.where(home_mask)[0][0])

            if pd.notna(g["timestamp"].iloc[0]) and pd.notna(g["timestamp"].iloc[first_home_idx]):
                time_to_home_s = (
                    g["timestamp"].iloc[first_home_idx] - g["timestamp"].iloc[0]
                ).total_seconds()
            else:
                time_to_home_s = np.nan

        elif success_from_log:
            first_home_idx = len(g) - 1

            if pd.notna(g["timestamp"].iloc[0]) and pd.notna(end_time):
                time_to_home_s = (
                    end_time - g["timestamp"].iloc[0]
                ).total_seconds()
            elif pd.notna(g["timestamp"].iloc[0]) and pd.notna(g["timestamp"].iloc[-1]):
                time_to_home_s = (
                    g["timestamp"].iloc[-1] - g["timestamp"].iloc[0]
                ).total_seconds()
            else:
                time_to_home_s = np.nan

        else:
            first_home_idx = np.nan
            time_to_home_s = max_trial_duration_s

        if pd.isna(time_to_home_s):
            time_to_home_s = max_trial_duration_s

        time_to_home_s = min(max(float(time_to_home_s), 0.0), float(max_trial_duration_s))

        rows.append({
            "trial": int(trial),
            "start_pos": start_pos,
            "n_active_samples": n_active_samples,
            "reached_home": reached_home,
            "success_from_position": success_from_position,
            "success_from_log": success_from_log,
            "end_reason": end_reason,
            "steps_to_home_sample_index": first_home_idx,
            "time_to_home_censored_s": time_to_home_s,
            "final_pos": final_pos,
            "abs_start_pos": abs(start_pos - task_goal_pos),
            "abs_final_pos": abs(final_pos - task_goal_pos),
        })

    return pd.DataFrame(rows)


# ============================================================
# RANDOM SIMULATION
# ============================================================

def simulate_random_trial_censored(
    start_pos,
    max_steps,
    max_travel,
    position_tolerance,
    task_goal_pos,
    movement_step_duration_s,
    max_trial_duration_s,
    rng,
    p_left,
    p_stay,
    p_right,
):
    pos = int(start_pos)

    for step in range(max_steps):
        direction = rng.choice(
            [-1, 0, 1],
            p=[p_left, p_stay, p_right],
        )

        pos = int(np.clip(pos + direction, -max_travel, max_travel))

        if abs(pos - task_goal_pos) <= position_tolerance:
            return {
                "sim_reached_home": True,
                "sim_steps_to_home": step + 1,
                "sim_time_to_home_censored_s": (step + 1) * movement_step_duration_s,
                "sim_final_pos": pos,
            }

    return {
        "sim_reached_home": False,
        "sim_steps_to_home": np.nan,
        "sim_time_to_home_censored_s": max_trial_duration_s,
        "sim_final_pos": pos,
    }


def run_censored_simulations_by_start_position(
    actual_trials,
    settings,
    seed,
    p_left,
    p_stay,
    p_right,
):
    rng = np.random.default_rng(seed)
    rows = []

    max_trial_duration_s = settings["max_trial_duration_s"]
    movement_step_duration_s = settings["movement_step_duration_s"]

    max_random_steps = int(np.floor(max_trial_duration_s / movement_step_duration_s))

    observed_start_positions = sorted(actual_trials["start_pos"].dropna().unique())

    for start_pos in observed_start_positions:
        for sim_id in range(N_SIM_PER_START_POSITION):
            result = simulate_random_trial_censored(
                start_pos=int(start_pos),
                max_steps=max_random_steps,
                max_travel=settings["max_travel"],
                position_tolerance=settings["position_tolerance"],
                task_goal_pos=settings["task_goal_pos"],
                movement_step_duration_s=movement_step_duration_s,
                max_trial_duration_s=max_trial_duration_s,
                rng=rng,
                p_left=p_left,
                p_stay=p_stay,
                p_right=p_right,
            )

            rows.append({
                "start_pos": int(start_pos),
                "sim_id": sim_id,
                **result,
            })

    return pd.DataFrame(rows)


# ============================================================
# Z-SCORES
# ============================================================

def compute_censored_z_scores(actual_trials, sim_df):
    rows = []

    for _, trial in actual_trials.iterrows():
        start_pos = int(trial["start_pos"])

        sim_times = sim_df.loc[
            sim_df["start_pos"] == start_pos,
            "sim_time_to_home_censored_s",
        ].dropna()

        if len(sim_times) < 2:
            sim_mean = np.nan
            sim_std = np.nan
            z = np.nan
        else:
            sim_mean = float(sim_times.mean())
            sim_std = float(sim_times.std(ddof=1))

            if sim_std > 0:
                z = (float(trial["time_to_home_censored_s"]) - sim_mean) / sim_std
            else:
                z = np.nan

        row = trial.to_dict()
        row["sim_mean_time_to_home_censored_s"] = sim_mean
        row["sim_std_time_to_home_censored_s"] = sim_std
        row["z_score_censored"] = z
        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# SUMMARY PRINTING
# ============================================================

def summarize_recording(actual_with_z, sim_df, settings):
    z = actual_with_z["z_score_censored"].dropna()

    if len(z) > 0:
        n_z_lt_0 = int(np.sum(z < 0))
        n_z_gt_0 = int(np.sum(z > 0))
        n_z_nonzero = n_z_lt_0 + n_z_gt_0

        if n_z_nonzero > 0:
            sign_result = binomtest(
                k=n_z_lt_0,
                n=n_z_nonzero,
                p=0.5,
                alternative="greater",
            )
            p_sign_z_lt_0 = sign_result.pvalue
        else:
            p_sign_z_lt_0 = np.nan
    else:
        n_z_lt_0 = 0
        n_z_gt_0 = 0
        n_z_nonzero = 0
        p_sign_z_lt_0 = np.nan

    if len(z) > 0:
        try:
            wilcoxon_result = wilcoxon(
                z,
                alternative="less",
                zero_method="wilcox",
            )
            p_wilcoxon_z_less_0 = wilcoxon_result.pvalue
        except ValueError:
            p_wilcoxon_z_less_0 = np.nan
    else:
        p_wilcoxon_z_less_0 = np.nan

    n_trials = len(actual_with_z)
    n_valid_z = len(z)

    n_success = int(actual_with_z["reached_home"].sum())
    success_rate = 100 * n_success / n_trials if n_trials else np.nan

    summary = {
        "analysis_group": actual_with_z["analysis_group"].iloc[0],
        "animal": actual_with_z["animal"].iloc[0],
        "animal_label": actual_with_z["animal_label"].iloc[0],
        "recording_label": actual_with_z["recording_label"].iloc[0],

        "n_trials": n_trials,
        "n_valid_z": n_valid_z,
        "n_reached_home": n_success,
        "success_rate_percent": success_rate,

        "observed_mean_censored_time_s": actual_with_z["time_to_home_censored_s"].mean(),
        "observed_median_censored_time_s": actual_with_z["time_to_home_censored_s"].median(),
        "simulated_mean_censored_time_s": sim_df["sim_time_to_home_censored_s"].mean(),
        "simulated_median_censored_time_s": sim_df["sim_time_to_home_censored_s"].median(),
        "simulated_reached_home_rate_percent": 100 * sim_df["sim_reached_home"].mean(),

        "mean_z": z.mean() if n_valid_z else np.nan,
        "median_z": z.median() if n_valid_z else np.nan,
        "q1_z": z.quantile(0.25) if n_valid_z else np.nan,
        "q3_z": z.quantile(0.75) if n_valid_z else np.nan,
        "min_z": z.min() if n_valid_z else np.nan,
        "max_z": z.max() if n_valid_z else np.nan,

        "frac_z_lt_0_percent": 100 * np.mean(z < 0) if n_valid_z else np.nan,
        "frac_z_lt_minus1_percent": 100 * np.mean(z < -1) if n_valid_z else np.nan,
        "frac_z_lt_minus1_96_percent": 100 * np.mean(z < -1.96) if n_valid_z else np.nan,
        "frac_z_gt_0_percent": 100 * np.mean(z > 0) if n_valid_z else np.nan,
        "frac_z_gt_1_percent": 100 * np.mean(z > 1) if n_valid_z else np.nan,
        "frac_z_gt_1_96_percent": 100 * np.mean(z > 1.96) if n_valid_z else np.nan,

        "max_travel": settings["max_travel"],
        "position_tolerance": settings["position_tolerance"],
        "task_goal_pos": settings["task_goal_pos"],
        "max_trial_duration_s": settings["max_trial_duration_s"],
        "movement_step_duration_s": settings["movement_step_duration_s"],
        "n_sim_per_start_position": N_SIM_PER_START_POSITION,
        "p_left": P_LEFT,
        "p_stay": P_STAY,
        "p_right": P_RIGHT,

        "p_wilcoxon_z_less_0": p_wilcoxon_z_less_0,
        "p_sign_z_lt_0": p_sign_z_lt_0,
        "n_z_lt_0": n_z_lt_0,
        "n_z_gt_0": n_z_gt_0,
        "n_z_nonzero": n_z_nonzero
    }

    return summary


def print_recording_summary(summary, actual_with_z):
    label = summary["recording_label"]

    print("\n" + "=" * 100)
    print(f"CENSORED RANDOM BASELINE SUMMARY: {label}")
    print("=" * 100)

    print(f"Analysis group: {summary['analysis_group']}")
    print(f"Animal: {summary['animal_label']} ({summary['animal']})")

    print("\n--- Task and simulation settings ---")
    print(f"Task goal position: {summary['task_goal_pos']}")
    print(f"Max travel: ±{summary['max_travel']}")
    print(f"Position tolerance: {summary['position_tolerance']}")
    print(f"Max trial duration: {summary['max_trial_duration_s']:.3f} s")
    print(f"Movement step duration in simulation: {summary['movement_step_duration_s']:.3f} s")
    print(f"Simulations per starting position: {summary['n_sim_per_start_position']}")
    print(f"P(left), P(stay), P(right): {summary['p_left']:.3f}, {summary['p_stay']:.3f}, {summary['p_right']:.3f}")

    print("\n--- Trial outcomes ---")
    print(f"Completed trials included: {summary['n_trials']}")
    print(
        f"Reached home: {summary['n_reached_home']} / {summary['n_trials']} "
        f"({summary['success_rate_percent']:.1f}%)"
    )
    print(f"Observed mean censored time-to-home: {summary['observed_mean_censored_time_s']:.3f} s")
    print(f"Observed median censored time-to-home: {summary['observed_median_censored_time_s']:.3f} s")
    print(f"Simulated mean censored time-to-home: {summary['simulated_mean_censored_time_s']:.3f} s")
    print(f"Simulated median censored time-to-home: {summary['simulated_median_censored_time_s']:.3f} s")
    print(f"Simulated reached-home rate: {summary['simulated_reached_home_rate_percent']:.1f}%")

    print("\n--- Censored Z-score summary ---")
    print(f"Valid Z-score trials: {summary['n_valid_z']}")
    print(f"Mean Z-score: {summary['mean_z']:.3f}")
    print(f"Median Z-score: {summary['median_z']:.3f}")
    print(
        f"Wilcoxon signed-rank test, Z < 0: "
        f"p = {summary['p_wilcoxon_z_less_0']:.3e}"
    )
    print(f"IQR Z-score: {summary['q1_z']:.3f} to {summary['q3_z']:.3f}")
    print(f"Minimum Z-score: {summary['min_z']:.3f}")
    print(f"Maximum Z-score: {summary['max_z']:.3f}")

    print("\n--- Faster than random baseline ---")
    print(f"Z < 0: {summary['frac_z_lt_0_percent']:.1f}%")
    print(f"Z < -1: {summary['frac_z_lt_minus1_percent']:.1f}%")
    print(f"Z < -1.96: {summary['frac_z_lt_minus1_96_percent']:.1f}%")

    print(
        f"Sign/binomial test, fraction Z < 0 > 50%: "
        f"{summary['n_z_lt_0']}/{summary['n_z_nonzero']} trials, "
        f"p = {summary['p_sign_z_lt_0']:.3e}"
    )

    print("\n--- Slower than random baseline ---")
    print(f"Z > 0: {summary['frac_z_gt_0_percent']:.1f}%")
    print(f"Z > 1: {summary['frac_z_gt_1_percent']:.1f}%")
    print(f"Z > 1.96: {summary['frac_z_gt_1_96_percent']:.1f}%")

    print("\n--- Start-position counts ---")
    start_counts = (
        actual_with_z
        .groupby("start_pos")
        .size()
        .reset_index(name="n_trials")
        .sort_values("start_pos")
    )

    for _, row in start_counts.iterrows():
        print(f"Start position {int(row['start_pos']):>3}: {int(row['n_trials'])} trials")

    print("\n--- Thesis-friendly interpretation sentence ---")
    print(
        f"{label}: the median censored Z-score was {summary['median_z']:.2f} "
        f"(IQR {summary['q1_z']:.2f} to {summary['q3_z']:.2f}), with "
        f"{summary['frac_z_lt_0_percent']:.1f}% of trials faster than the matched "
        f"non-directed random baseline and {summary['frac_z_lt_minus1_percent']:.1f}% "
        f"of trials more than one simulated standard deviation faster than random."
    )

    print("=" * 100 + "\n")


def print_group_summaries(summary_df, all_z):
    print("\n" + "#" * 100)
    print("GROUP-LEVEL DESCRIPTIVE SUMMARY")
    print("#" * 100)

    print("\n--- Recording-level summary table ---")
    cols = [
        "analysis_group",
        "animal",
        "recording_label",
        "n_trials",
        "success_rate_percent",
        "median_z",
        "q1_z",
        "q3_z",
        "frac_z_lt_0_percent",
        "frac_z_lt_minus1_percent",
        "frac_z_lt_minus1_96_percent",
        "p_wilcoxon_z_less_0",
        "p_sign_z_lt_0",
    ]
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n--- Main four BMI recordings only ---")
    main = summary_df[summary_df["analysis_group"] == "main"].copy()
    main_z = all_z[all_z["analysis_group"] == "main"]["z_score_censored"].dropna()

    if not main.empty and len(main_z) > 0:
        print(f"Main recordings: {len(main)}")
        print(f"Total completed trials: {int(main['n_trials'].sum())}")
        print(f"Pooled descriptive median Z-score: {main_z.median():.3f}")
        print(f"Pooled descriptive IQR Z-score: {main_z.quantile(0.25):.3f} to {main_z.quantile(0.75):.3f}")
        print(f"Pooled descriptive fraction Z < 0: {100 * np.mean(main_z < 0):.1f}%")
        print(f"Pooled descriptive fraction Z < -1: {100 * np.mean(main_z < -1):.1f}%")
        print(f"Pooled descriptive fraction Z < -1.96: {100 * np.mean(main_z < -1.96):.1f}%")

        print("\nAnimal-level descriptive values for main recordings:")
        for animal, d in all_z[all_z["analysis_group"] == "main"].groupby("animal"):
            z = d["z_score_censored"].dropna()
            print(
                f"{animal}: n={len(z)}, median Z={z.median():.3f}, "
                f"IQR {z.quantile(0.25):.3f} to {z.quantile(0.75):.3f}, "
                f"Z<0={100*np.mean(z < 0):.1f}%"
            )

    print("\nNote: pooled values are descriptive only. Recording-level values should remain visible in the Results figure.")
    print("#" * 100 + "\n")


# ============================================================
# MAIN
# ============================================================

def main():
    if not np.isclose(P_LEFT + P_STAY + P_RIGHT, 1.0):
        raise ValueError("P_LEFT + P_STAY + P_RIGHT must sum to 1.")

    if SAVE_OUTPUTS:
        BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_actual_z = []
    all_sim = []
    summaries = []

    print("\n" + "#" * 100)
    print("STARTING CENSORED RANDOM BASELINE ANALYSIS")
    print("#" * 100)

    for rec_meta in RECORDINGS:
        label = rec_meta["recording_label"]
        label_safe = safe_name(label)

        combined_df, actual_trials, settings = load_and_extract_recording(rec_meta)

        sim_df = run_censored_simulations_by_start_position(
            actual_trials=actual_trials,
            settings=settings,
            seed=RANDOM_SEED,
            p_left=P_LEFT,
            p_stay=P_STAY,
            p_right=P_RIGHT,
        )

        actual_with_z = compute_censored_z_scores(
            actual_trials=actual_trials,
            sim_df=sim_df,
        )

        for key, value in rec_meta.items():
            if key != "file_path":
                sim_df[key] = value

        sim_df["recording_label"] = label
        sim_df["recording_label_safe"] = label_safe

        actual_with_z["recording_label_safe"] = label_safe

        summary = summarize_recording(
            actual_with_z=actual_with_z,
            sim_df=sim_df,
            settings=settings,
        )

        summaries.append(summary)
        all_actual_z.append(actual_with_z)
        all_sim.append(sim_df)

        print_recording_summary(summary, actual_with_z)

        if SAVE_OUTPUTS:
            rec_out = BASE_OUTPUT_DIR / label_safe
            rec_out.mkdir(parents=True, exist_ok=True)

            actual_with_z.to_csv(
                rec_out / f"{label_safe}_actual_trials_censored_z_scores.csv",
                index=False,
            )

            sim_df.to_csv(
                rec_out / f"{label_safe}_simulated_trials_censored.csv",
                index=False,
            )

            pd.DataFrame([summary]).to_csv(
                rec_out / f"{label_safe}_summary.csv",
                index=False,
            )

            print(f"[SAVED] {rec_out}")

    summary_df = pd.DataFrame(summaries)
    all_z_df = pd.concat(all_actual_z, ignore_index=True)
    all_sim_df = pd.concat(all_sim, ignore_index=True)

    print_group_summaries(summary_df, all_z_df)

    if SAVE_OUTPUTS:
        summary_df.to_csv(
            BASE_OUTPUT_DIR / "all_recordings_censored_random_baseline_summary.csv",
            index=False,
        )

        all_z_df.to_csv(
            BASE_OUTPUT_DIR / "all_recordings_actual_trials_censored_z_scores.csv",
            index=False,
        )

        all_sim_df.to_csv(
            BASE_OUTPUT_DIR / "all_recordings_simulated_trials_censored.csv",
            index=False,
        )

        print("\n" + "=" * 100)
        print("ALL OUTPUTS SAVED")
        print("=" * 100)
        print(BASE_OUTPUT_DIR)
        print("=" * 100 + "\n")

    return summary_df, all_z_df, all_sim_df


if __name__ == "__main__":
    summary_df, all_z_df, all_sim_df = main()