"""
Figure 1: Synchronized runtime overview

Scientific rationale
--------------------
This figure validates whether the closed-loop experiment can be reconstructed
on a shared time axis. It shows trial state, motor position, target position,
decoder output, command events, motor step events, and reward delivery together.

The figure is useful because it checks whether the main software and hardware
components behaved as one synchronized system:
- trial-state machine
- motorized stage
- target updates
- BMI decoder output
- serial command events
- Arduino-confirmed motor steps
- reward logging

The script expects reconstructed CSV tables generated from the HDF5 file:
- runtime_table.csv
- motor_table.csv

The figure is saved as PNG and PDF.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os


# ============================================================
# USER SETTINGS
# ============================================================

RUNTIME_TABLE_DIR = Path(
    os.getenv(
        "RUNTIME_TABLE_DIR",
        "./data/runtime_tables"
    )
)

RECORDING_BASENAME = os.getenv(
    "RUNTIME_OVERVIEW_RECORDING_BASENAME",
    "example_recording"
)

RUNTIME_CSV = Path(
    os.getenv(
        "RUNTIME_OVERVIEW_RUNTIME_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_runtime_table.csv"
    )
)

MOTOR_CSV = Path(
    os.getenv(
        "RUNTIME_OVERVIEW_MOTOR_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_motor_table.csv"
    )
)

TRIAL_CSV = Path(
    os.getenv(
        "RUNTIME_OVERVIEW_TRIAL_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_trial_table.csv"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "RUNTIME_OVERVIEW_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "figure_1_output"
    )
)

FIGURE_BASENAME = os.getenv(
    "RUNTIME_OVERVIEW_FIGURE_BASENAME",
    "figure_1_synchronized_runtime_overview"
)

# Choose one:
# "full"               -> plot the full session
# "first_active_trials" -> plot the first N trials that contain ACTIVE samples
# "manual"             -> use MANUAL_START_S and MANUAL_END_S
WINDOW_MODE = "manual"

N_ACTIVE_TRIALS = 66
MANUAL_START_S = 0
MANUAL_END_S = 300

MAX_TRAVEL_STEPS = 15

# Validation metric settings
COMMAND_MATCH_WINDOW_S = 0.5

SAVE_DPI = 600

# ============================================================
# STYLE SETTINGS
# ============================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

STATE_COLORS = {
    "CALIBRATING": "#dceaf7",
    "REST": "#eeeeee",
    "POSITIONING": "#fff1b8",
    "ACTIVE": "#dff2df",
}

STATE_ORDER = ["CALIBRATING", "REST", "POSITIONING", "ACTIVE"]
STATE_TO_Y = {state: i for i, state in enumerate(STATE_ORDER)}

COLOR_MOTOR = "black"
COLOR_TARGET = "#1f77b4"
COLOR_DECODER = "#54278f"
COLOR_FORWARD = "#2ca25f"
COLOR_BACKWARD = "#de2d26"
COLOR_GOTO = "#fdae6b"
COLOR_REWARD = "#08519c"
COLOR_SUCCESS = "#238b45"
COLOR_TIMEOUT = "#bdbdbd"


# ============================================================
# HELPERS
# ============================================================

def require_columns(df, required, table_name):
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"{table_name} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def load_tables(runtime_csv, motor_csv, trial_csv=None):
    runtime = pd.read_csv(runtime_csv)
    motor = pd.read_csv(motor_csv)

    require_columns(
        runtime,
        ["t", "trial_counter", "trial_state", "motor_pos", "target_pos", "decision", "cmd"],
        "runtime_table",
    )

    require_columns(
        motor,
        ["t", "step_dir", "step_pos"],
        "motor_table",
    )

    runtime["t"] = pd.to_datetime(runtime["t"], errors="coerce")
    motor["t"] = pd.to_datetime(motor["t"], errors="coerce")

    runtime = runtime.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    motor = motor.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    if runtime.empty:
        raise ValueError("runtime_table contains no valid timestamps.")

    trial = None
    if trial_csv is not None and Path(trial_csv).exists():
        trial = pd.read_csv(trial_csv)

        if "end_t" in trial.columns:
            trial["end_t"] = pd.to_datetime(trial["end_t"], errors="coerce")

        if "success" in trial.columns:
            trial["success"] = trial["success"].astype(str).str.lower().isin(["true", "1", "yes"])

        if "timeout" in trial.columns:
            trial["timeout"] = trial["timeout"].astype(str).str.lower().isin(["true", "1", "yes"])

    t0 = runtime["t"].iloc[0]
    runtime["time_s"] = (runtime["t"] - t0).dt.total_seconds()
    motor["time_s"] = (motor["t"] - t0).dt.total_seconds()

    if trial is not None and "end_t" in trial.columns:
        trial["time_s"] = (trial["end_t"] - t0).dt.total_seconds()

    runtime["trial_state"] = runtime["trial_state"].astype(str)
    runtime["cmd"] = runtime["cmd"].fillna("-").astype(str)

    return runtime, motor, trial


def select_plot_window(runtime):
    if WINDOW_MODE == "full":
        start_s = float(runtime["time_s"].min())
        end_s = float(runtime["time_s"].max())

    elif WINDOW_MODE == "manual":
        start_s = float(MANUAL_START_S)
        end_s = float(MANUAL_END_S)

    elif WINDOW_MODE == "first_active_trials":
        active = runtime[runtime["trial_state"] == "ACTIVE"].copy()

        if active.empty:
            print("[WARNING] No ACTIVE samples found. Falling back to first 120 seconds.")
            start_s = float(runtime["time_s"].min())
            end_s = min(float(runtime["time_s"].max()), start_s + 120)
        else:
            active_trials = (
                active["trial_counter"]
                .dropna()
                .astype(int)
                .drop_duplicates()
                .head(N_ACTIVE_TRIALS)
                .tolist()
            )

            sub = runtime[runtime["trial_counter"].isin(active_trials)]
            start_s = float(sub["time_s"].min())
            end_s = float(sub["time_s"].max())

            padding = 5.0
            start_s = max(float(runtime["time_s"].min()), start_s - padding)
            end_s = min(float(runtime["time_s"].max()), end_s + padding)

    else:
        raise ValueError(f"Unknown WINDOW_MODE: {WINDOW_MODE}")

    return start_s, end_s


def crop_to_window(runtime, motor, trial, start_s, end_s):
    runtime_w = runtime[(runtime["time_s"] >= start_s) & (runtime["time_s"] <= end_s)].copy()
    motor_w = motor[(motor["time_s"] >= start_s) & (motor["time_s"] <= end_s)].copy()

    if runtime_w.empty:
        raise ValueError("Selected plotting window contains no runtime samples.")

    runtime_w["plot_time_s"] = runtime_w["time_s"] - start_s
    motor_w["plot_time_s"] = motor_w["time_s"] - start_s

    trial_w = None
    if trial is not None and "time_s" in trial.columns:
        trial_w = trial[(trial["time_s"] >= start_s) & (trial["time_s"] <= end_s)].copy()
        trial_w["plot_time_s"] = trial_w["time_s"] - start_s

    return runtime_w, motor_w, trial_w


def contiguous_state_segments(runtime_window):
    df = runtime_window[["plot_time_s", "trial_state"]].copy()
    df = df.dropna(subset=["plot_time_s"])

    change_id = (df["trial_state"] != df["trial_state"].shift()).cumsum()

    segments = []
    for _, sub in df.groupby(change_id):
        state = str(sub["trial_state"].iloc[0])
        start = float(sub["plot_time_s"].iloc[0])
        end = float(sub["plot_time_s"].iloc[-1])

        if end <= start:
            end = start + 1e-6

        segments.append((start, end, state))

    return segments


def add_state_background(ax, runtime_window, alpha=0.35):
    for start, end, state in contiguous_state_segments(runtime_window):
        ax.axvspan(
            start,
            end,
            color=STATE_COLORS.get(state, "#ffffff"),
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def add_panel_label(ax, label):
    ax.text(
        0.008,
        0.93,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5),
        zorder=20,
    )


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="0.85", linewidth=0.45)
    ax.grid(True, axis="x", color="0.92", linewidth=0.35)


def extract_command_events(runtime_window):
    cmd_df = runtime_window.copy()
    cmd_df["cmd_clean"] = cmd_df["cmd"].fillna("-").astype(str)

    # Keep only transitions to avoid plotting repeated identical command samples.
    cmd_df["cmd_prev"] = cmd_df["cmd_clean"].shift()
    cmd_df = cmd_df[cmd_df["cmd_clean"] != cmd_df["cmd_prev"]].copy()

    f_events = cmd_df[cmd_df["cmd_clean"] == "F"]
    b_events = cmd_df[cmd_df["cmd_clean"] == "B"]
    g_events = cmd_df[cmd_df["cmd_clean"].str.match(r"^G-?\d+$", na=False)]

    return f_events, b_events, g_events


def extract_reward_events(runtime_window):
    """
    Convert reward_delivered from a sustained logged state into brief event times.

    This avoids suggesting that water was delivered throughout the full REST period.
    The function detects rising edges in the reward_delivered trace.
    """
    if "reward_delivered" not in runtime_window.columns:
        return pd.DataFrame(columns=["plot_time_s"])

    reward = runtime_window["reward_delivered"].fillna(0).astype(float)
    reward_binary = reward > 0

    rising_edge = reward_binary & (~reward_binary.shift(fill_value=False))
    reward_events = runtime_window.loc[rising_edge, ["plot_time_s"]].copy()

    return reward_events


def add_trial_outcome_lines(ax, trial_window):
    """
    Add small trial-end outcome markers to the motor panel.

    Success and timeout are intentionally subtle, because they should support
    interpretation of the trajectory without dominating the plot.
    """
    if trial_window is None or trial_window.empty:
        return

    has_success = "success" in trial_window.columns
    has_timeout = "timeout" in trial_window.columns

    ymin, ymax = ax.get_ylim()

    # Short vertical lines near the top of the motor panel.
    line_y0 = ymin #+ 0.03 * (ymax - ymin)
    line_y1 = ymax #+ 0.16 * (ymax - ymin)

    for _, row in trial_window.iterrows():
        x = row.get("plot_time_s", np.nan)
        if pd.isna(x):
            continue

        success = bool(row["success"]) if has_success else False
        timeout = bool(row["timeout"]) if has_timeout else False

        if success:
            color = COLOR_SUCCESS
            label = "Trial success"
        elif timeout:
            color = COLOR_TIMEOUT
            label = "Trial timeout"
        else:
            color = "0.5"
            label = "Trial end"

        ax.vlines(
            x,
            line_y0,
            line_y1,
            color=color,
            linewidth=0.8,
            alpha=0.75,
            zorder=8,
            label=label,
        )


def deduplicate_legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h

    if unique:
        ax.legend(unique.values(), unique.keys(), **kwargs)

# ============================================================
# SESSION-LEVEL VALIDATION METRICS
# ============================================================

def get_directional_command_events(runtime):
    """
    Extract directional F/B command events from the runtime table.

    Only command transitions are kept, so repeated samples with the same command
    are not counted as separate commands.
    """
    df = runtime.copy()
    df["cmd_clean"] = df["cmd"].fillna("-").astype(str)
    df["cmd_prev"] = df["cmd_clean"].shift()

    cmd_events = df[
        (df["cmd_clean"] != df["cmd_prev"]) &
        (df["cmd_clean"].isin(["F", "B"]))
    ].copy()

    cmd_events["expected_dir"] = np.where(cmd_events["cmd_clean"] == "F", 1, -1)

    return cmd_events


def calculate_trial_state_reliability(runtime, trial=None):
    """
    Quantify whether each trial followed a valid executable state sequence.

    A trial is counted as valid when:
    - it contains ACTIVE samples, and
    - it either returns to REST in the runtime table or has a logged trial end.

    POSITIONING is not required, because some trials can skip through
    POSITIONING very quickly when the selected start target is already equal
    to the current motor position.
    """
    trial_ids = sorted([
        int(x) for x in runtime["trial_counter"].dropna().unique()
        if int(x) > 0
    ])

    ended_trials = set()
    if trial is not None and not trial.empty and "trial_counter" in trial.columns:
        if "end_t" in trial.columns:
            ended_trials = set(
                trial.loc[trial["end_t"].notna(), "trial_counter"]
                .dropna()
                .astype(int)
                .tolist()
            )
        else:
            ended_trials = set(
                trial["trial_counter"]
                .dropna()
                .astype(int)
                .tolist()
            )

    rows = []

    for tr in trial_ids:
        sub = runtime[runtime["trial_counter"] == tr].copy()
        if sub.empty:
            continue

        states = sub["trial_state"].astype(str).tolist()
        unique_states = list(dict.fromkeys(states))

        has_positioning = "POSITIONING" in states
        has_active = "ACTIVE" in states

        if has_active:
            first_active_idx = states.index("ACTIVE")
            has_rest_after_active = any(
                s == "REST" for s in states[first_active_idx + 1:]
            )
        else:
            has_rest_after_active = False

        has_logged_end = int(tr) in ended_trials

        # Valid if the trial became active and either returned to REST
        # in the runtime trace or had a logged end event.
        valid_state_sequence = has_active and (has_rest_after_active or has_logged_end)

        # Useful annotation for debugging.
        if not has_active:
            invalid_reason = "No ACTIVE state"
        elif not (has_rest_after_active or has_logged_end):
            invalid_reason = "No REST after ACTIVE and no logged trial end"
        elif not has_positioning:
            invalid_reason = "Valid: skipped/instant POSITIONING"
        else:
            invalid_reason = "Valid"

        rows.append({
            "trial_counter": tr,
            "states_observed": " -> ".join(unique_states),
            "has_positioning": has_positioning,
            "has_active": has_active,
            "has_rest_after_active": has_rest_after_active,
            "has_logged_end": has_logged_end,
            "valid_state_sequence": valid_state_sequence,
            "note": invalid_reason,
        })

    details = pd.DataFrame(rows)

    if details.empty:
        return {
            "n_trials_checked": 0,
            "n_valid_state_sequences": 0,
            "pct_valid_state_sequences": np.nan,
            "details": details,
        }

    n_valid = int(details["valid_state_sequence"].sum())
    n_total = len(details)

    return {
        "n_trials_checked": n_total,
        "n_valid_state_sequences": n_valid,
        "pct_valid_state_sequences": 100 * n_valid / n_total,
        "details": details,
    }


def calculate_command_to_movement_reliability(runtime, motor, match_window_s=0.5, active_only=True):
    """
    Quantify whether F/B commands were followed by Arduino-confirmed motor steps.

    A command is counted as matched if the next unused motor step occurs within
    match_window_s after the command. Directional agreement is counted when the
    matched motor step has the same direction as the command.
    """
    cmd_events = get_directional_command_events(runtime)

    if active_only and "trial_state" in cmd_events.columns:
        cmd_events = cmd_events[cmd_events["trial_state"] == "ACTIVE"].copy()

    motor_steps = motor.dropna(subset=["time_s"]).copy()

    if "step_dir" not in motor_steps.columns:
        raise ValueError("motor table must contain a 'step_dir' column.")

    motor_steps = motor_steps.sort_values("time_s").reset_index(drop=True)
    motor_steps["used_for_match"] = False

    match_rows = []

    for _, cmd in cmd_events.iterrows():
        cmd_time = float(cmd["time_s"])
        expected_dir = int(cmd["expected_dir"])

        candidates = motor_steps[
            (~motor_steps["used_for_match"]) &
            (motor_steps["time_s"] >= cmd_time) &
            (motor_steps["time_s"] <= cmd_time + match_window_s)
        ].copy()

        if candidates.empty:
            match_rows.append({
                "command_time_s": cmd_time,
                "command": cmd["cmd_clean"],
                "expected_dir": expected_dir,
                "matched": False,
                "movement_time_s": np.nan,
                "latency_s": np.nan,
                "step_dir": np.nan,
                "direction_agreement": False,
            })
            continue

        matched_idx = candidates.index[0]
        matched_step = motor_steps.loc[matched_idx]

        motor_steps.loc[matched_idx, "used_for_match"] = True

        step_dir = matched_step["step_dir"]

        try:
            step_dir = int(step_dir)
        except Exception:
            step_dir = np.nan

        direction_agreement = (
            pd.notna(step_dir) and
            int(np.sign(step_dir)) == expected_dir
        )

        match_rows.append({
            "command_time_s": cmd_time,
            "command": cmd["cmd_clean"],
            "expected_dir": expected_dir,
            "matched": True,
            "movement_time_s": float(matched_step["time_s"]),
            "latency_s": float(matched_step["time_s"] - cmd_time),
            "step_dir": step_dir,
            "direction_agreement": bool(direction_agreement),
        })

    match_df = pd.DataFrame(match_rows)

    n_commands = len(match_df)
    n_matched = int(match_df["matched"].sum()) if n_commands > 0 else 0

    matched_only = match_df[match_df["matched"]].copy()

    n_direction_agree = (
        int(matched_only["direction_agreement"].sum())
        if not matched_only.empty else 0
    )

    return {
        "n_directional_commands": n_commands,
        "n_commands_matched_to_steps": n_matched,
        "pct_commands_matched_to_steps": 100 * n_matched / n_commands if n_commands > 0 else np.nan,
        "n_directional_agreements": n_direction_agree,
        "pct_directional_agreement": 100 * n_direction_agree / n_matched if n_matched > 0 else np.nan,
        "median_command_to_step_latency_s": float(matched_only["latency_s"].median()) if not matched_only.empty else np.nan,
        "mean_command_to_step_latency_s": float(matched_only["latency_s"].mean()) if not matched_only.empty else np.nan,
        "details": match_df,
    }


def calculate_travel_bound_compliance(runtime, max_travel_steps):
    """
    Quantify whether the motor position stayed within the allowed travel bounds.
    """
    pos = runtime["motor_pos"].dropna().astype(float)

    if pos.empty:
        return {
            "n_motor_position_samples": 0,
            "n_samples_within_travel_bounds": 0,
            "pct_samples_within_travel_bounds": np.nan,
            "min_motor_pos": np.nan,
            "max_motor_pos": np.nan,
        }

    within = pos.abs() <= max_travel_steps

    return {
        "n_motor_position_samples": int(len(pos)),
        "n_samples_within_travel_bounds": int(within.sum()),
        "pct_samples_within_travel_bounds": 100 * within.sum() / len(pos),
        "min_motor_pos": float(pos.min()),
        "max_motor_pos": float(pos.max()),
    }


def calculate_success_label_consistency(trial, success_position=0, position_tolerance=0):
    """
    Quantify whether successful trials ended inside the success zone.

    For the current StopAtZero BMI/RE task, success_position = 0 is appropriate.
    If later you use another success target, change success_position.
    """
    if trial is None or trial.empty:
        return {
            "n_success_trials": 0,
            "n_success_trials_in_success_zone": 0,
            "pct_success_trials_in_success_zone": np.nan,
            "details": pd.DataFrame(),
        }

    if "success" not in trial.columns or "final_pos" not in trial.columns:
        return {
            "n_success_trials": np.nan,
            "n_success_trials_in_success_zone": np.nan,
            "pct_success_trials_in_success_zone": np.nan,
            "details": pd.DataFrame(),
        }

    success_trials = trial[trial["success"] == True].copy()

    if success_trials.empty:
        return {
            "n_success_trials": 0,
            "n_success_trials_in_success_zone": 0,
            "pct_success_trials_in_success_zone": np.nan,
            "details": success_trials,
        }

    success_trials["distance_from_success_zone"] = (
        success_trials["final_pos"].astype(float) - success_position
    ).abs()

    success_trials["in_success_zone"] = (
        success_trials["distance_from_success_zone"] <= position_tolerance
    )

    n_success = len(success_trials)
    n_consistent = int(success_trials["in_success_zone"].sum())

    return {
        "n_success_trials": n_success,
        "n_success_trials_in_success_zone": n_consistent,
        "pct_success_trials_in_success_zone": 100 * n_consistent / n_success,
        "details": success_trials,
    }

def calculate_trial_outcome_counts(trial):
    """
    Count trial outcomes from the reconstructed trial table.

    This does not use start_pos or final_pos, because those values can be
    misleading when reconstructed from sampled runtime rows.
    """
    if trial is None or trial.empty:
        return {
            "n_trials_with_logged_outcome": 0,
            "n_success": np.nan,
            "n_timeout": np.nan,
            "success_rate_percent": np.nan,
        }

    n_trials = len(trial)

    if "success" in trial.columns:
        n_success = int(trial["success"].sum())
    else:
        n_success = np.nan

    if "timeout" in trial.columns:
        n_timeout = int(trial["timeout"].sum())
    else:
        n_timeout = np.nan

    success_rate = (
        100 * n_success / n_trials
        if pd.notna(n_success) and n_trials > 0
        else np.nan
    )

    return {
        "n_trials_with_logged_outcome": n_trials,
        "n_success": n_success,
        "n_timeout": n_timeout,
        "success_rate_percent": success_rate,
    }

def calculate_runtime_validation_metrics(
    runtime,
    motor,
    trial,
    max_travel_steps,
    command_match_window_s=0.5,
):
    """
    Calculate session-level validation metrics for Figure 1.
    """
    state_metrics = calculate_trial_state_reliability(runtime, trial)

    command_metrics = calculate_command_to_movement_reliability(
        runtime=runtime,
        motor=motor,
        match_window_s=command_match_window_s,
        active_only=True,
    )

    travel_metrics = calculate_travel_bound_compliance(
        runtime=runtime,
        max_travel_steps=max_travel_steps,
    )

    outcome_metrics = calculate_trial_outcome_counts(trial)

    summary = {
        "n_trials_checked": state_metrics["n_trials_checked"],
        "n_valid_state_sequences": state_metrics["n_valid_state_sequences"],
        "pct_valid_state_sequences": state_metrics["pct_valid_state_sequences"],

        "n_directional_commands_active": command_metrics["n_directional_commands"],
        "n_commands_matched_to_steps": command_metrics["n_commands_matched_to_steps"],
        "pct_commands_matched_to_steps": command_metrics["pct_commands_matched_to_steps"],
        "n_directional_agreements": command_metrics["n_directional_agreements"],
        "pct_directional_agreement": command_metrics["pct_directional_agreement"],
        "median_command_to_step_latency_s": command_metrics["median_command_to_step_latency_s"],
        "mean_command_to_step_latency_s": command_metrics["mean_command_to_step_latency_s"],

        "n_motor_position_samples": travel_metrics["n_motor_position_samples"],
        "n_samples_within_travel_bounds": travel_metrics["n_samples_within_travel_bounds"],
        "pct_samples_within_travel_bounds": travel_metrics["pct_samples_within_travel_bounds"],
        "min_motor_pos": travel_metrics["min_motor_pos"],
        "max_motor_pos": travel_metrics["max_motor_pos"],

            "n_trials_with_logged_outcome": outcome_metrics["n_trials_with_logged_outcome"],
            "n_success": outcome_metrics["n_success"],
            "n_timeout": outcome_metrics["n_timeout"],
            "success_rate_percent": outcome_metrics["success_rate_percent"],
    }

    details = {
        "state_sequence_details": state_metrics["details"],
        "command_match_details": command_metrics["details"],
    }

    return pd.DataFrame([summary]), details


def print_runtime_validation_summary(metrics_df):
    """
    Print the most important metrics in a readable format.
    """
    if metrics_df.empty:
        print("[WARNING] No validation metrics available.")
        return

    m = metrics_df.iloc[0]

    print("\n================ RUNTIME VALIDATION SUMMARY ================\n")

    print(
        f"Valid trial-state sequences: "
        f"{int(m['n_valid_state_sequences'])} / {int(m['n_trials_checked'])} "
        f"({m['pct_valid_state_sequences']:.1f}%)"
    )

    print(
        f"Directional commands matched to motor steps: "
        f"{int(m['n_commands_matched_to_steps'])} / {int(m['n_directional_commands_active'])} "
        f"({m['pct_commands_matched_to_steps']:.1f}%)"
    )

    print(
        f"Directional agreement of matched commands: "
        f"{int(m['n_directional_agreements'])} / {int(m['n_commands_matched_to_steps'])} "
        f"({m['pct_directional_agreement']:.1f}%)"
    )

    print(
        f"Median command-to-step latency: "
        f"{m['median_command_to_step_latency_s']:.3f} s"
    )

    print(
        f"Motor samples within travel bounds: "
        f"{int(m['n_samples_within_travel_bounds'])} / {int(m['n_motor_position_samples'])} "
        f"({m['pct_samples_within_travel_bounds']:.1f}%)"
    )

    print(
        f"Observed motor range: "
        f"{m['min_motor_pos']:.0f} to {m['max_motor_pos']:.0f} steps"
    )

    if pd.notna(m["success_rate_percent"]):
        print(
            f"Logged trial outcomes: "
            f"{int(m['n_trials_with_logged_outcome'])} trials | "
            f"{int(m['n_success'])} success, "
            f"{int(m['n_timeout'])} timeout "
            f"({m['success_rate_percent']:.1f}% success)"
        )
    else:
        print("Logged trial outcomes: not available")

    print("\n============================================================\n")


def save_runtime_validation_metrics(metrics_df, details, output_dir, basename):
    """
    Save summary and detailed validation metrics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / f"{basename}_runtime_validation_metrics.csv"
    metrics_df.to_csv(summary_path, index=False)

    for name, df in details.items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            df.to_csv(output_dir / f"{basename}_{name}.csv", index=False)

    print(f"[SAVED] {summary_path}")
# ============================================================
# MAIN FIGURE FUNCTION
# ============================================================

def make_figure_1(runtime_csv, motor_csv, trial_csv, output_dir, basename):
    runtime, motor, trial = load_tables(runtime_csv, motor_csv, trial_csv)

    # ------------------------------------------------------------
    # Session-level validation metrics
    # ------------------------------------------------------------
    metrics_df, metric_details = calculate_runtime_validation_metrics(
        runtime=runtime,
        motor=motor,
        trial=trial,
        max_travel_steps=MAX_TRAVEL_STEPS,
        command_match_window_s=COMMAND_MATCH_WINDOW_S,
    )

    print_runtime_validation_summary(metrics_df)

    save_runtime_validation_metrics(
        metrics_df=metrics_df,
        details=metric_details,
        output_dir=output_dir,
        basename=basename,
    )

    start_s, end_s = select_plot_window(runtime)
    runtime_w, motor_w, trial_w = crop_to_window(runtime, motor, trial, start_s, end_s)

    xmax = float(runtime_w["plot_time_s"].max())

    fig, axes = plt.subplots(
        nrows=5,
        ncols=1,
        figsize=(11.2, 8.0),
        sharex=True,
        gridspec_kw={
            "height_ratios": [0.9, 1.45, 1.0, 0.9, 0.8],
            "hspace": 0.22,
        },
    )

    ax_state, ax_motor, ax_decision, ax_cmd, ax_reward = axes

    fig.suptitle(
        "Synchronized runtime overview",
        x=0.13,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Trial state
    # ------------------------------------------------------------
    add_state_background(ax_state, runtime_w, alpha=0.85)

    state_y = runtime_w["trial_state"].map(STATE_TO_Y)
    ax_state.step(
        runtime_w["plot_time_s"],
        state_y,
        where="post",
        color="black",
        linewidth=1.0,
        zorder=5,
    )

    ax_state.set_yticks(list(STATE_TO_Y.values()))
    ax_state.set_yticklabels(list(STATE_TO_Y.keys()))
    ax_state.set_ylabel("State")
    add_panel_label(ax_state, "A")
    clean_axis(ax_state)

    state_legend_handles = [
        Patch(facecolor=STATE_COLORS[state], edgecolor="none", label=state)
        for state in STATE_ORDER
    ]

    ax_state.legend(
        handles=state_legend_handles,
        loc="upper right",
        frameon=False,
        ncol=4,
        handlelength=1.2,
        columnspacing=0.9,
        bbox_to_anchor=(1.0, 1.27),
        borderaxespad=0,
    )

    # Trial labels, placed above the state trace.
    trial_change = runtime_w["trial_counter"] != runtime_w["trial_counter"].shift()
    trial_rows = runtime_w[trial_change & runtime_w["trial_counter"].notna()]

    for _, row in trial_rows.iterrows():
        tr = int(row["trial_counter"])
        if tr > 0:
            ax_state.axvline(row["plot_time_s"], color="0.25", linewidth=0.4, alpha=0.25)
            ax_state.text(
                row["plot_time_s"],
                1.03,
                f"T{tr}",
                transform=ax_state.get_xaxis_transform(),
                fontsize=7,
                rotation=90,
                va="bottom",
                ha="center",
                color="0.35",
                clip_on=False,
            )

    # ------------------------------------------------------------
    # B. Motor and target position
    # ------------------------------------------------------------
    add_state_background(ax_motor, runtime_w, alpha=0.22)

    ax_motor.plot(
        runtime_w["plot_time_s"],
        runtime_w["motor_pos"],
        color=COLOR_MOTOR,
        linewidth=1.2,
        label="Motor position",
        zorder=4,
    )

    ax_motor.plot(
        runtime_w["plot_time_s"],
        runtime_w["target_pos"],
        color=COLOR_TARGET,
        linewidth=1.2,
        linestyle="--",
        label="Target position",
        zorder=4,
    )

    if not motor_w.empty:
        forward_steps = motor_w[motor_w["step_dir"] > 0]
        backward_steps = motor_w[motor_w["step_dir"] < 0]

        ax_motor.scatter(
            forward_steps["plot_time_s"],
            forward_steps["step_pos"],
            s=20,
            marker="^",
            color=COLOR_FORWARD,
            edgecolor="white",
            linewidth=0.35,
            label="Forward step",
            zorder=6,
        )

        ax_motor.scatter(
            backward_steps["plot_time_s"],
            backward_steps["step_pos"],
            s=20,
            marker="v",
            color=COLOR_BACKWARD,
            edgecolor="white",
            linewidth=0.35,
            label="Backward step",
            zorder=6,
        )

    # Fixed travel limits.
    ax_motor.set_ylim(-MAX_TRAVEL_STEPS - 0.5, MAX_TRAVEL_STEPS + 0.5)
    ax_motor.axhline(MAX_TRAVEL_STEPS, color="0.65", linewidth=0.6, linestyle=":", zorder=1)
    ax_motor.axhline(-MAX_TRAVEL_STEPS, color="0.65", linewidth=0.6, linestyle=":", zorder=1)

    # Trial outcome lines must be added after setting y-limits.
    add_trial_outcome_lines(ax_motor, trial_w)

    ax_motor.set_ylabel("Position\n(steps)")
    deduplicate_legend(
        ax_motor,
        loc="upper right",
        frameon=False,
        ncol=3,
        handlelength=2.0,
        columnspacing=1.2,
    )
    add_panel_label(ax_motor, "B")
    clean_axis(ax_motor)

    # ------------------------------------------------------------
    # C. Decoder output
    # ------------------------------------------------------------
    add_state_background(ax_decision, runtime_w, alpha=0.22)

    ax_decision.axhline(0, color="0.25", linewidth=0.7)
    ax_decision.step(
        runtime_w["plot_time_s"],
        runtime_w["decision"],
        where="post",
        color=COLOR_DECODER,
        linewidth=1.05,
        zorder=4,
    )

    ax_decision.set_ylabel("Decoder\noutput")
    ax_decision.set_ylim(-1.1, 1.1)
    ax_decision.set_yticks([-1, 0, 1])
    add_panel_label(ax_decision, "C")
    clean_axis(ax_decision)

    # ------------------------------------------------------------
    # D. Command events
    # ------------------------------------------------------------
    add_state_background(ax_cmd, runtime_w, alpha=0.22)

    f_events, b_events, g_events = extract_command_events(runtime_w)

    ax_cmd.axhline(0, color="0.25", linewidth=0.7)

    if not f_events.empty:
        ax_cmd.vlines(
            f_events["plot_time_s"],
            0,
            1,
            color=COLOR_FORWARD,
            linewidth=0.9,
            label="F command",
            zorder=4,
        )

    if not b_events.empty:
        ax_cmd.vlines(
            b_events["plot_time_s"],
            0,
            -1,
            color=COLOR_BACKWARD,
            linewidth=0.9,
            label="B command",
            zorder=4,
        )

    if not g_events.empty:
        ax_cmd.scatter(
            g_events["plot_time_s"],
            np.zeros(len(g_events)),
            marker="D",
            s=24,
            color=COLOR_GOTO,
            edgecolor="black",
            linewidth=0.3,
            label="Goto command",
            zorder=6,
        )

    ax_cmd.set_ylim(-1.25, 1.25)
    ax_cmd.set_yticks([-1, 0, 1])
    ax_cmd.set_yticklabels(["B", "0", "F"])
    ax_cmd.set_ylabel("Command")

    ax_cmd.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.03),
        frameon=False,
        ncol=3,
        handlelength=1.6,
        columnspacing=1.0,
        borderaxespad=0,
    )

    add_panel_label(ax_cmd, "D")
    clean_axis(ax_cmd)

    # ------------------------------------------------------------
    # E. Reward events
    # ------------------------------------------------------------
    add_state_background(ax_reward, runtime_w, alpha=0.22)

    reward_events = extract_reward_events(runtime_w)

    ax_reward.axhline(0, color="0.25", linewidth=0.7)

    if not reward_events.empty:
        ax_reward.vlines(
            reward_events["plot_time_s"],
            0,
            1,
            color=COLOR_REWARD,
            linewidth=1.4,
            zorder=5,
        )

        ax_reward.scatter(
            reward_events["plot_time_s"],
            np.ones(len(reward_events)),
            s=18,
            color=COLOR_REWARD,
            edgecolor="white",
            linewidth=0.35,
            zorder=6,
            label="Reward event",
        )
    else:
        ax_reward.text(
            0.5,
            0.5,
            "No reward events detected",
            transform=ax_reward.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color="0.35",
        )

    ax_reward.set_ylim(-0.1, 1.2)
    ax_reward.set_yticks([0, 1])
    ax_reward.set_ylabel("Reward")
    ax_reward.set_xlabel("Time from plotted window start (s)")

    if not reward_events.empty:
        ax_reward.legend(loc="upper right", frameon=False)

    add_panel_label(ax_reward, "E")
    clean_axis(ax_reward)

    # ------------------------------------------------------------
    # Final layout
    # ------------------------------------------------------------
    for ax in axes:
        ax.set_xlim(0, xmax)

    fig.subplots_adjust(
        left=0.13,
        right=0.985,
        top=0.92,
        bottom=0.075,
        hspace=0.22,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / f"{basename}.png"
    pdf_path = output_dir / f"{basename}.pdf"

    fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.show()
    print(f"[SAVED] {png_path}")
    print(f"[SAVED] {pdf_path}")
    print()
    print("Plotted window:")
    print(f"  Start:    {start_s:.2f} s from session start")
    print(f"  End:      {end_s:.2f} s from session start")
    print(f"  Duration: {end_s - start_s:.2f} s")
    print(f"  Runtime samples: {len(runtime_w)}")
    print(f"  Motor events:    {len(motor_w)}")
    if trial_w is not None:
        print(f"  Trial ends:      {len(trial_w)}")
    print(f"  Reward events:   {len(reward_events)}")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    make_figure_1(
        runtime_csv=RUNTIME_CSV,
        motor_csv=MOTOR_CSV,
        trial_csv=TRIAL_CSV,
        output_dir=OUTPUT_DIR,
        basename=FIGURE_BASENAME,
    )