"""
Figure 2: Trial-state execution and motor consistency

This script creates a full-session validation figure for repeated task execution
and bounded motor behaviour. It complements Figure 1 by moving from an example
runtime window to full-session summary metrics.

The figure validates:
- whether the task state machine was executed repeatedly
- how many trials ended in success or timeout
- how trial durations were distributed
- whether motor position remained inside the configured travel limits
- whether motor step events were discrete and consistent

The figure is saved as PNG and PDF.
A compact analysis summary is printed and saved as CSV.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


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
    "TRIAL_EXECUTION_RECORDING_BASENAME",
    "example_recording"
)

RUNTIME_CSV = Path(
    os.getenv(
        "TRIAL_EXECUTION_RUNTIME_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_runtime_table.csv"
    )
)

MOTOR_CSV = Path(
    os.getenv(
        "TRIAL_EXECUTION_MOTOR_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_motor_table.csv"
    )
)

TRIAL_CSV = Path(
    os.getenv(
        "TRIAL_EXECUTION_TRIAL_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_trial_table.csv"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "TRIAL_EXECUTION_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "figure_2_output"
    )
)

FIGURE_BASENAME = os.getenv(
    "TRIAL_EXECUTION_FIGURE_BASENAME",
    "figure_2_trial_state_and_motor_consistency"
)

# Set this to the travel range used in the recording.
# BMI live acquisition script: often ±15
# Rotary encoder recordings: often ±10
MAX_TRAVEL_STEPS = 15

COMMAND_MATCH_WINDOW_S = 0.5

SAVE_DPI = 600

# Duration plotting
TRIAL_DURATION_COLUMN = "active_duration_s"        # "duration_s" or "active_duration_s"
KDE_GRID_POINTS = 300
KDE_BANDWIDTH_FACTOR = 1.0                  # lower = sharper, higher = smoother

# Optional duration limit for plotting.
# Set to None to use automatic limits.
DURATION_XLIM = None                        # example: (0, 50)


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

COLOR_SUCCESS = "#238b45"
COLOR_TIMEOUT = "#9e9e9e"
COLOR_DURATION = "#3182bd"
COLOR_KDE = "#08519c"
COLOR_MOTOR = "black"
COLOR_STEP = "#54278f"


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


def load_tables(runtime_csv, motor_csv, trial_csv):
    runtime = pd.read_csv(runtime_csv)
    motor = pd.read_csv(motor_csv)
    trial = pd.read_csv(trial_csv)

    require_columns(
        runtime,
        ["t", "trial_counter", "trial_state", "motor_pos"],
        "runtime_table",
    )

    require_columns(
        motor,
        ["t", "step_pos"],
        "motor_table",
    )

    require_columns(
        trial,
        ["trial_counter", TRIAL_DURATION_COLUMN, "success", "timeout"],
        "trial_table",
    )

    runtime["t"] = pd.to_datetime(runtime["t"], errors="coerce")
    motor["t"] = pd.to_datetime(motor["t"], errors="coerce")

    if "start_t" in trial.columns:
        trial["start_t"] = pd.to_datetime(trial["start_t"], errors="coerce")
    if "active_start_t" in trial.columns:
        trial["active_start_t"] = pd.to_datetime(trial["active_start_t"], errors="coerce")
    if "end_t" in trial.columns:
        trial["end_t"] = pd.to_datetime(trial["end_t"], errors="coerce")

    runtime = runtime.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    motor = motor.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    if runtime.empty:
        raise ValueError("runtime_table contains no valid timestamps.")

    t0 = runtime["t"].iloc[0]

    runtime["time_s"] = (runtime["t"] - t0).dt.total_seconds()
    motor["time_s"] = (motor["t"] - t0).dt.total_seconds()

    if "end_t" in trial.columns:
        trial["time_s"] = (trial["end_t"] - t0).dt.total_seconds()

    runtime["trial_state"] = runtime["trial_state"].astype(str)

    trial["success"] = trial["success"].astype(str).str.lower().isin(["true", "1", "yes"])
    trial["timeout"] = trial["timeout"].astype(str).str.lower().isin(["true", "1", "yes"])

    return runtime, motor, trial


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="0.85", linewidth=0.45)
    ax.grid(True, axis="x", color="0.92", linewidth=0.35)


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


def contiguous_state_segments(runtime):
    df = runtime[["time_s", "trial_state"]].copy()
    df = df.dropna(subset=["time_s"])

    change_id = (df["trial_state"] != df["trial_state"].shift()).cumsum()

    segments = []
    for _, sub in df.groupby(change_id):
        state = str(sub["trial_state"].iloc[0])
        start = float(sub["time_s"].iloc[0])
        end = float(sub["time_s"].iloc[-1])

        if end <= start:
            end = start + 1e-6

        segments.append((start, end, state))

    return segments


def add_state_background(ax, runtime, alpha=0.35):
    for start, end, state in contiguous_state_segments(runtime):
        ax.axvspan(
            start,
            end,
            color=STATE_COLORS.get(state, "#ffffff"),
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def gaussian_kde_manual(values, grid, bandwidth=None):
    """
    Gaussian kernel density estimate implemented with numpy.

    This avoids needing scipy. The returned density integrates approximately
    to 1 over the grid.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.full_like(grid, np.nan, dtype=float), np.nan

    n = len(values)
    std = np.std(values, ddof=1)

    if bandwidth is None:
        # Silverman's rule of thumb.
        bandwidth = 1.06 * std * n ** (-1 / 5)

    bandwidth = float(bandwidth) * KDE_BANDWIDTH_FACTOR

    if not np.isfinite(bandwidth) or bandwidth <= 0:
        bandwidth = max(np.nanstd(values), 1e-6)

    z = (grid[:, None] - values[None, :]) / bandwidth
    density = np.exp(-0.5 * z ** 2).sum(axis=1)
    density /= n * bandwidth * np.sqrt(2 * np.pi)

    return density, bandwidth

def get_directional_command_events(runtime):
    """
    Extract F/B command transitions from the runtime table.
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


def calculate_command_match_details(runtime, motor, match_window_s=0.5, active_only=True):
    """
    Match F/B command events to the next unused Arduino step acknowledgement.

    This measures timing between the software command and the Arduino-reported
    step event. It should be interpreted as command-to-step acknowledgement
    latency, not necessarily exact physical arrival time.
    """
    if "cmd" not in runtime.columns:
        return pd.DataFrame()

    cmd_events = get_directional_command_events(runtime)

    if active_only and "trial_state" in cmd_events.columns:
        cmd_events = cmd_events[cmd_events["trial_state"] == "ACTIVE"].copy()

    motor_steps = motor.dropna(subset=["time_s"]).copy()

    if motor_steps.empty or "step_dir" not in motor_steps.columns:
        return pd.DataFrame()

    motor_steps = motor_steps.sort_values("time_s").reset_index(drop=True)
    motor_steps["used_for_match"] = False

    rows = []

    for _, cmd in cmd_events.iterrows():
        cmd_time = float(cmd["time_s"])
        expected_dir = int(cmd["expected_dir"])

        candidates = motor_steps[
            (~motor_steps["used_for_match"]) &
            (motor_steps["time_s"] >= cmd_time) &
            (motor_steps["time_s"] <= cmd_time + match_window_s)
        ].copy()

        if candidates.empty:
            rows.append({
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

        step_dir = pd.to_numeric(matched_step["step_dir"], errors="coerce")
        direction_agreement = (
            pd.notna(step_dir) and int(np.sign(step_dir)) == expected_dir
        )

        rows.append({
            "command_time_s": cmd_time,
            "command": cmd["cmd_clean"],
            "expected_dir": expected_dir,
            "matched": True,
            "movement_time_s": float(matched_step["time_s"]),
            "latency_s": float(matched_step["time_s"] - cmd_time),
            "step_dir": step_dir,
            "direction_agreement": bool(direction_agreement),
        })

    return pd.DataFrame(rows)

def calculate_step_sizes(motor):
    """
    Estimate step size from consecutive acknowledged step positions.

    For normal discrete motor control, absolute position changes should mostly
    be 1 step. Larger jumps can occur if the table includes goto movements or
    if samples are missing.
    """
    if motor.empty or "step_pos" not in motor.columns:
        return pd.Series(dtype=float)

    step_pos = pd.to_numeric(motor["step_pos"], errors="coerce").dropna()
    step_size = step_pos.diff().dropna()

    return step_size


def deduplicate_legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h

    if unique:
        ax.legend(unique.values(), unique.keys(), **kwargs)


# ============================================================
# ANALYSIS METRICS
# ============================================================

def calculate_figure2_metrics(runtime, motor, trial, max_travel_steps):
    durations = pd.to_numeric(trial[TRIAL_DURATION_COLUMN], errors="coerce").dropna()

    if "active_duration_s" in trial.columns:
        active_durations = pd.to_numeric(trial["active_duration_s"], errors="coerce").dropna()
    else:
        active_durations = pd.Series(dtype=float)

    n_trials = len(trial)
    n_success = int(trial["success"].sum()) if "success" in trial.columns else np.nan
    n_timeout = int(trial["timeout"].sum()) if "timeout" in trial.columns else np.nan

    success_rate = (
        100 * n_success / n_trials
        if pd.notna(n_success) and n_trials > 0
        else np.nan
    )

    runtime_duration_s = (
        float(runtime["time_s"].max() - runtime["time_s"].min())
        if not runtime.empty else np.nan
    )

    motor_pos = pd.to_numeric(runtime["motor_pos"], errors="coerce").dropna()
    within_bounds = motor_pos.abs() <= max_travel_steps if not motor_pos.empty else pd.Series(dtype=bool)

    motor_steps = len(motor)

    step_sizes = calculate_step_sizes(motor)
    abs_step_sizes = step_sizes.abs()

    if len(abs_step_sizes) > 0:
        median_abs_step_size = float(abs_step_sizes.median())
        n_nonunit_step_changes = int((abs_step_sizes != 1).sum())
        pct_nonunit_step_changes = 100 * n_nonunit_step_changes / len(abs_step_sizes)
    else:
        median_abs_step_size = np.nan
        n_nonunit_step_changes = np.nan
        pct_nonunit_step_changes = np.nan

    state_counts = runtime["trial_state"].value_counts().to_dict()

    metrics = {
        "runtime_duration_s": runtime_duration_s,
        "n_runtime_samples": len(runtime),

        "n_trials": n_trials,
        "n_success": n_success,
        "n_timeout": n_timeout,
        "success_rate_percent": success_rate,

        "mean_trial_duration_s": float(durations.mean()) if len(durations) else np.nan,
        "median_trial_duration_s": float(durations.median()) if len(durations) else np.nan,
        "min_trial_duration_s": float(durations.min()) if len(durations) else np.nan,
        "max_trial_duration_s": float(durations.max()) if len(durations) else np.nan,

        "mean_active_duration_s": float(active_durations.mean()) if len(active_durations) else np.nan,
        "median_active_duration_s": float(active_durations.median()) if len(active_durations) else np.nan,

        "n_motor_step_events": motor_steps,
        "min_motor_pos": float(motor_pos.min()) if len(motor_pos) else np.nan,
        "max_motor_pos": float(motor_pos.max()) if len(motor_pos) else np.nan,
        "n_motor_position_samples": int(len(motor_pos)),
        "n_motor_samples_within_bounds": int(within_bounds.sum()) if len(motor_pos) else 0,
        "pct_motor_samples_within_bounds": (
            100 * within_bounds.sum() / len(motor_pos)
            if len(motor_pos) else np.nan
        ),

        "n_position_changes_from_step_table": int(len(abs_step_sizes)),
        "median_abs_position_change": median_abs_step_size,
        "n_nonunit_position_changes": n_nonunit_step_changes,
        "pct_nonunit_position_changes": pct_nonunit_step_changes,

        "n_calibrating_samples": int(state_counts.get("CALIBRATING", 0)),
        "n_rest_samples": int(state_counts.get("REST", 0)),
        "n_positioning_samples": int(state_counts.get("POSITIONING", 0)),
        "n_active_samples": int(state_counts.get("ACTIVE", 0)),
    }

    command_match_df = calculate_command_match_details(
        runtime=runtime,
        motor=motor,
        match_window_s=COMMAND_MATCH_WINDOW_S,
        active_only=True,
    )

    matched = command_match_df[command_match_df["matched"] == True].copy()

    metrics["n_directional_commands_active"] = len(command_match_df)
    metrics["n_commands_matched_to_steps"] = int(command_match_df["matched"].sum()) if len(command_match_df) else 0
    metrics["pct_commands_matched_to_steps"] = (
        100 * command_match_df["matched"].sum() / len(command_match_df)
        if len(command_match_df) else np.nan
    )
    metrics["median_command_to_step_latency_ms"] = (
        float(matched["latency_s"].median() * 1000)
        if not matched.empty else np.nan
    )
    metrics["pct_directional_agreement"] = (
        100 * matched["direction_agreement"].sum() / len(matched)
        if not matched.empty else np.nan
    )

    if "step_dir" in motor.columns:
        step_mag = pd.to_numeric(motor["step_dir"], errors="coerce").dropna().abs()
        metrics["n_step_events_with_unit_direction"] = int((step_mag == 1).sum())
        metrics["pct_step_events_with_unit_direction"] = (
            100 * (step_mag == 1).sum() / len(step_mag)
            if len(step_mag) else np.nan
        )
    return pd.DataFrame([metrics])


def print_figure2_summary(metrics_df):
    if metrics_df.empty:
        print("[WARNING] No Figure 2 metrics available.")
        return

    m = metrics_df.iloc[0]

    print("\n================ TRIAL EXECUTION AND MOTOR CONSISTENCY SUMMARY ================\n")

    print(f"Runtime duration: {m['runtime_duration_s']:.1f} s")
    print(f"Runtime samples: {int(m['n_runtime_samples'])}")

    print(
        f"Logged trials: {int(m['n_trials'])} | "
        f"{int(m['n_success'])} success, "
        f"{int(m['n_timeout'])} timeout "
        f"({m['success_rate_percent']:.1f}% success)"
    )

    print(
        f"Trial duration: median {m['median_trial_duration_s']:.2f} s, "
        f"mean {m['mean_trial_duration_s']:.2f} s, "
        f"range {m['min_trial_duration_s']:.2f} to {m['max_trial_duration_s']:.2f} s"
    )

    if pd.notna(m["median_active_duration_s"]):
        print(
            f"Active duration: median {m['median_active_duration_s']:.2f} s, "
            f"mean {m['mean_active_duration_s']:.2f} s"
        )

    print(f"Motor step acknowledgements/events: {int(m['n_motor_step_events'])}")

    print(
        f"Motor samples within travel bounds: "
        f"{int(m['n_motor_samples_within_bounds'])} / {int(m['n_motor_position_samples'])} "
        f"({m['pct_motor_samples_within_bounds']:.1f}%)"
    )

    print(
        f"Observed motor range: "
        f"{m['min_motor_pos']:.0f} to {m['max_motor_pos']:.0f} steps"
    )

    if pd.notna(m["median_abs_position_change"]):
        print(
            f"Median absolute position change between step events: "
            f"{m['median_abs_position_change']:.1f} steps"
        )

        print(
            f"Non-unit position changes in step table: "
            f"{int(m['n_nonunit_position_changes'])} / "
            f"{int(m['n_position_changes_from_step_table'])} "
            f"({m['pct_nonunit_position_changes']:.1f}%)"
        )

    print(
        f"Runtime state samples: "
        f"{int(m['n_calibrating_samples'])} calibrating, "
        f"{int(m['n_rest_samples'])} rest, "
        f"{int(m['n_positioning_samples'])} positioning, "
        f"{int(m['n_active_samples'])} active"
    )

    print(
        f"Directional commands matched to step acknowledgements: "
        f"{int(m['n_commands_matched_to_steps'])} / {int(m['n_directional_commands_active'])} "
        f"({m['pct_commands_matched_to_steps']:.1f}%)"
    )

    print(
        f"Median command-to-step acknowledgement latency: "
        f"{m['median_command_to_step_latency_ms']:.1f} ms"
    )

    print(
        f"Directional agreement of matched step acknowledgements: "
        f"{m['pct_directional_agreement']:.1f}%"
    )

    print(
        f"Step-event directional magnitude = 1: "
        f"{int(m['n_step_events_with_unit_direction'])} events "
        f"({m['pct_step_events_with_unit_direction']:.1f}%)"
    )

    print("\n=============================================================================\n")


def save_figure2_metrics(metrics_df, output_dir, basename):
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / f"{basename}_analysis_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print(f"[SAVED] {metrics_path}")


# ============================================================
# MAIN FIGURE FUNCTION
# ============================================================

def make_figure_2(runtime_csv, motor_csv, trial_csv, output_dir, basename):
    runtime, motor, trial = load_tables(runtime_csv, motor_csv, trial_csv)

    metrics_df = calculate_figure2_metrics(
        runtime=runtime,
        motor=motor,
        trial=trial,
        max_travel_steps=MAX_TRAVEL_STEPS,
    )

    print_figure2_summary(metrics_df)
    save_figure2_metrics(metrics_df, output_dir, basename)

    fig, axes = plt.subplots(
        nrows=5,
        ncols=1,
        figsize=(11.2, 8.3),
        gridspec_kw={
            "height_ratios": [0.9, 1.0, 1.25, 1.4, 1.05],
            "hspace": 0.34,
        },
    )

    ax_state, ax_outcome, ax_duration, ax_motor, ax_step = axes

    fig.suptitle(
        "Trial-state execution and motor consistency",
        x=0.13,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Full-session state timeline
    # ------------------------------------------------------------
    add_state_background(ax_state, runtime, alpha=0.85)

    state_y = runtime["trial_state"].map(STATE_TO_Y)
    ax_state.step(
        runtime["time_s"],
        state_y,
        where="post",
        color="black",
        linewidth=0.9,
        zorder=5,
    )

    ax_state.set_yticks(list(STATE_TO_Y.values()))
    ax_state.set_yticklabels(list(STATE_TO_Y.keys()))
    ax_state.set_ylabel("State")
    ax_state.set_xlim(runtime["time_s"].min(), runtime["time_s"].max())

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
        bbox_to_anchor=(1.0, 1.26),
        borderaxespad=0,
    )

    add_panel_label(ax_state, "A")
    clean_axis(ax_state)

    # ------------------------------------------------------------
    # B. Trial outcome counts
    # ------------------------------------------------------------
    n_success = int(trial["success"].sum())
    n_timeout = int(trial["timeout"].sum())

    outcome_labels = ["Success", "Timeout"]
    outcome_values = [n_success, n_timeout]
    outcome_colors = [COLOR_SUCCESS, COLOR_TIMEOUT]

    bars = ax_outcome.bar(
        outcome_labels,
        outcome_values,
        color=outcome_colors,
        edgecolor="black",
        linewidth=0.5,
        width=0.55,
        zorder=4,
    )

    for bar, value in zip(bars, outcome_values):
        ax_outcome.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax_outcome.set_ylabel("Number\nof trials")
    ax_outcome.set_title("Trial outcomes", loc="left", fontsize=10)
    add_panel_label(ax_outcome, "B")
    clean_axis(ax_outcome)

    # ------------------------------------------------------------
    # C. Successful trial duration distribution with Gaussian KDE
    # ------------------------------------------------------------
    duration_df = trial.copy()
    duration_df[TRIAL_DURATION_COLUMN] = pd.to_numeric(
        duration_df[TRIAL_DURATION_COLUMN],
        errors="coerce",
    )

    duration_df = duration_df.dropna(subset=[TRIAL_DURATION_COLUMN])

    # Use only successful trials for the duration distribution.
    # Timeout trials are counted in panel B but excluded here because their
    # durations are capped by the timeout limit and would dominate the KDE.
    success_duration_df = duration_df[duration_df["success"] == True].copy()
    success_durations = success_duration_df[TRIAL_DURATION_COLUMN].to_numpy()

    if len(success_durations) > 0:
        if DURATION_XLIM is not None:
            duration_xlim = DURATION_XLIM
        else:
            d_min = max(0, np.nanmin(success_durations) - 1)
            d_max = np.nanmax(success_durations) + 1
            duration_xlim = (d_min, d_max)

        bins = np.linspace(duration_xlim[0], duration_xlim[1], 14)

        ax_duration.hist(
            success_durations,
            bins=bins,
            density=True,
            alpha=0.60,
            color=COLOR_SUCCESS,
            edgecolor="white",
            linewidth=0.5,
            label="Successful trials",
            zorder=3,
        )

        if len(success_durations) >= 2:
            grid = np.linspace(duration_xlim[0], duration_xlim[1], KDE_GRID_POINTS)
            density, bandwidth = gaussian_kde_manual(success_durations, grid)

            ax_duration.plot(
                grid,
                density,
                color=COLOR_KDE,
                linewidth=1.8,
                label="Gaussian KDE",
                zorder=5,
            )

            ax_duration.text(
                0.98,
                0.92,
                f"bandwidth = {bandwidth:.2f} s",
                transform=ax_duration.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                color="0.35",
            )

        median_duration = np.nanmedian(success_durations)

        ax_duration.axvline(
            median_duration,
            color="black",
            linestyle=":",
            linewidth=1.0,
            label="Median",
            zorder=6,
        )

        ax_duration.set_xlim(duration_xlim)

    else:
        ax_duration.text(
            0.5,
            0.5,
            "No successful trials available",
            transform=ax_duration.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="0.35",
        )

    ax_duration.set_ylabel("Density")
    ax_duration.set_xlabel("Successful active trial duration (s)")
    ax_duration.set_title("Successful trial duration distribution", loc="left", fontsize=10)
    ax_duration.legend(loc="upper right", frameon=False)
    add_panel_label(ax_duration, "C")
    clean_axis(ax_duration)

    # ------------------------------------------------------------
    # D. Full-session motor position
    # ------------------------------------------------------------
    add_state_background(ax_motor, runtime, alpha=0.18)

    ax_motor.plot(
        runtime["time_s"],
        runtime["motor_pos"],
        color=COLOR_MOTOR,
        linewidth=0.95,
        label="Motor position",
        zorder=4,
    )

    ax_motor.axhline(
        MAX_TRAVEL_STEPS,
        color="0.45",
        linestyle=":",
        linewidth=0.9,
        label="Travel limits",
        zorder=5,
    )

    ax_motor.axhline(
        -MAX_TRAVEL_STEPS,
        color="0.45",
        linestyle=":",
        linewidth=0.9,
        zorder=5,
    )

    ax_motor.set_ylim(-MAX_TRAVEL_STEPS - 3, MAX_TRAVEL_STEPS + 3)
    ax_motor.set_xlim(runtime["time_s"].min(), runtime["time_s"].max())
    ax_motor.set_ylabel("Position\n(steps)")
    ax_motor.set_xlabel("Time from session start (s)")
    ax_motor.set_title("Full-session motor position", loc="left", fontsize=10)
    ax_motor.legend(
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        borderaxespad=0,
    )
    add_panel_label(ax_motor, "D")
    clean_axis(ax_motor)

    # ------------------------------------------------------------
    # E. Command-to-step latency distribution
    # ------------------------------------------------------------
    command_match_df = calculate_command_match_details(
        runtime=runtime,
        motor=motor,
        match_window_s=COMMAND_MATCH_WINDOW_S,
        active_only=True,
    )

    matched = command_match_df[command_match_df["matched"] == True].copy()
    latencies_ms = matched["latency_s"].dropna().to_numpy() * 1000

    if len(latencies_ms) > 0:
        ax_step.hist(
            latencies_ms,
            bins=20,
            color=COLOR_STEP,
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )

        median_latency = np.nanmedian(latencies_ms)

        ax_step.axvline(
            median_latency,
            color="black",
            linestyle=":",
            linewidth=1.0,
            label=f"Median = {median_latency:.1f} ms",
            zorder=6,
        )

        ax_step.set_xlabel("Command-to-step latency (ms)")
        ax_step.legend(loc="upper right", frameon=False)

    else:
        ax_step.text(
            0.5,
            0.5,
            "No matched command-step events available",
            transform=ax_step.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="0.35",
        )
        ax_step.set_xlabel("Command-to-step latency (ms)")

    ax_step.set_ylabel("Count")
    ax_step.set_title("Command-to-step timing", loc="left", fontsize=10)
    add_panel_label(ax_step, "E")
    clean_axis(ax_step)

    # ------------------------------------------------------------
    # Final layout
    # ------------------------------------------------------------
    fig.subplots_adjust(
        left=0.13,
        right=0.86,
        top=0.92,
        bottom=0.075,
        hspace=0.36,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / f"{basename}.png"
    pdf_path = output_dir / f"{basename}.pdf"

    fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    # plt.close(fig)
    plt.show()
    
    print(f"[SAVED] {png_path}")
    print(f"[SAVED] {pdf_path}")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    make_figure_2(
        runtime_csv=RUNTIME_CSV,
        motor_csv=MOTOR_CSV,
        trial_csv=TRIAL_CSV,
        output_dir=OUTPUT_DIR,
        basename=FIGURE_BASENAME,
    )