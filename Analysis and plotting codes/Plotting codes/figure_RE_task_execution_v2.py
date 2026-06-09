"""
Figure: Behavioural task execution and encoder-driven interaction.

This script creates a multi-panel example figure from the behavioural tables.

Compared with the previous version:
- Motor-step events are shown directly in Panel B.
- Forward steps are green and backward steps are red.
- Panel C is now a compact behavioural movement summary instead of another
  tick-event raster.
- Panel D shows TTL lick events together with the reward-delivery trace.
- A detailed analysis summary is printed and saved as CSV, similar to the
  previous runtime validation figures.

The figure is meant to support the Behavioural Task Execution subsection.

Input tables:
- behaviour_runtime_ticks.csv
- behaviour_steps.csv
- behaviour_trials.csv
- behaviour_ttl_events.csv

Output:
- PNG figure
- PDF figure
- CSV summary for the selected window
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import h5py


# ============================================================
# USER SETTINGS
# ============================================================
DATA_DIR = Path(
    os.getenv(
        "RE_ANALYSIS_DATA_DIR",
        "./data/re_analysis"
    )
)

TABLE_DIR = Path(
    os.getenv(
        "RE_ANALYSIS_TABLE_DIR",
        DATA_DIR / "analysis_tables"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "RE_TASK_EXECUTION_FIGURE_OUTPUT_DIR",
        TABLE_DIR / "figures"
    )
)

FIGURE_BASENAME = os.getenv(
    "RE_TASK_EXECUTION_FIGURE_BASENAME",
    "figure_behaviour_task_execution_example_v3"
)

POSITION_TOLERANCE = 0

TTL_HIGH_THRESHOLD = 0.5
TTL_DEBOUNCE_SAMPLES = 3

SAVE_DPI = 700

# ------------------------------------------------------------
# Manual window selection
# ------------------------------------------------------------
# Set MANUAL_FILE_NAME to the exact file name from the tables.
#
# Example:
# MANUAL_FILE_NAME = "recording_data_260408_RE_N1.h5"
# MANUAL_WINDOW_START_S = 20
# MANUAL_WINDOW_DURATION_S = 140
#
# Use None for automatic selection.
# ------------------------------------------------------------

MANUAL_FILE_NAME = os.getenv("RE_TASK_EXECUTION_MANUAL_FILE_NAME", "example_recording.h5")
MANUAL_WINDOW_START_S = int(os.getenv("RE_TASK_EXECUTION_MANUAL_WINDOW_START_S", 1200))
MANUAL_WINDOW_DURATION_S = int(os.getenv("RE_TASK_EXECUTION_MANUAL_WINDOW_DURATION_S", 500))

# If automatic selection is used, choose a session with TTL events if possible.
PREFER_TTL_EXAMPLE = True

MAX_TRAVEL_STEPS = 10


# ============================================================
# STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.titlesize": 10.5,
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
    "REST": "#f0f0f0",
    "POSITIONING": "#fee8a8",
    "ACTIVE": "#d9ead3",
    "CALIBRATING": "#dceaf7",
}

STATE_ORDER = ["REST", "POSITIONING", "ACTIVE"]
STATE_TO_Y = {state: i for i, state in enumerate(STATE_ORDER)}

COLOR_MOTOR = "#111111"
COLOR_TARGET = "#4d4d4d"
COLOR_LIMIT = "#9e9e9e"
COLOR_TRAVEL_REGION = "#e6e6e6"

COLOR_FORWARD = "#238b45"
COLOR_BACKWARD = "#b2182b"
COLOR_TOWARD = "#238b45"
COLOR_AWAY = "#b2182b"
COLOR_OTHER = "#737373"

COLOR_TTL_ACTIVE = "#54278f"
COLOR_TTL_OTHER = "#9e9e9e"
COLOR_REWARD = "#6baed6"


# ============================================================
# HELPERS
# ============================================================

def load_tables():
    runtime = pd.read_csv(TABLE_DIR / "behaviour_runtime_ticks.csv", low_memory=False)
    steps = pd.read_csv(TABLE_DIR / "behaviour_steps.csv", low_memory=False)
    trials = pd.read_csv(TABLE_DIR / "behaviour_trials.csv", low_memory=False)

    ttl_path = TABLE_DIR / "behaviour_ttl_events.csv"
    if ttl_path.exists():
        ttl = pd.read_csv(ttl_path, low_memory=False)
    else:
        ttl = pd.DataFrame()

    for df, time_cols in [
        (runtime, ["t"]),
        (steps, ["step_t"]),
        (trials, ["start_t", "active_start_t", "end_t"]),
        (ttl, ["ttl_t", "matched_runtime_t"]),
    ]:
        for col in time_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in ["success", "timeout", "reached_target_ever"]:
        if col in trials.columns:
            trials[col] = df_bool(trials[col])

    for col in [
        "toward_target",
        "away_from_target",
        "neutral_to_target",
        "is_active_encoder_step",
        "valid_discrete_step",
    ]:
        if col in steps.columns:
            steps[col] = df_bool(steps[col])

    if not ttl.empty and "is_active_ttl_event" in ttl.columns:
        ttl["is_active_ttl_event"] = df_bool(ttl["is_active_ttl_event"])

    numeric_runtime_cols = [
        "time_s",
        "trial_counter",
        "motor_pos",
        "start_target",
        "active_target",
        "reward_delivered",
        "lick_detected",
        "ttl_pulse_detected",
    ]

    for col in numeric_runtime_cols:
        if col in runtime.columns:
            runtime[col] = pd.to_numeric(runtime[col], errors="coerce")

    numeric_step_cols = [
        "time_s",
        "trial_counter",
        "step_dir",
        "step_pos",
        "distance_before",
        "distance_after",
        "delta_distance",
    ]

    for col in numeric_step_cols:
        if col in steps.columns:
            steps[col] = pd.to_numeric(steps[col], errors="coerce")

    numeric_trial_cols = [
        "trial_counter",
        "active_duration_s",
        "total_duration_s",
        "start_position",
        "target_position",
        "end_position",
    ]

    for col in numeric_trial_cols:
        if col in trials.columns:
            trials[col] = pd.to_numeric(trials[col], errors="coerce")

    if not ttl.empty and "time_s" in ttl.columns:
        ttl["time_s"] = pd.to_numeric(ttl["time_s"], errors="coerce")

    return runtime, steps, trials, ttl


def df_bool(series):
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="0.88", linewidth=0.45)
    ax.grid(True, axis="x", color="0.94", linewidth=0.35)


def add_panel_label(ax, label):
    ax.text(
        0.006,
        0.92,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5),
        zorder=30,
    )

def load_raw_ttl_trace_from_h5(file_name, start_s, end_s, runtime_file):
    """
    Load a compact raw TTL trace from the selected HDF5 file.

    The HDF5 file stores TTL data as buffers in /bonsai/ttl_data with one
    timestamp per buffer in /bonsai/ttl_timestamps. Instead of expanding every
    sample inside each buffer, this function summarizes each buffer by:
    - maximum TTL value
    - number of samples above threshold
    - binary high/low state after debounce

    This is enough to show whether the TTL signal was present and aligned with
    the runtime logs.
    """
    h5_path = DATA_DIR / file_name

    if not h5_path.exists():
        print(f"[TTL] HDF5 file not found: {h5_path}")
        return pd.DataFrame()

    with h5py.File(h5_path, "r") as h5:
        if "bonsai/ttl_data" not in h5 or "bonsai/ttl_timestamps" not in h5:
            print(f"[TTL] No raw TTL data in {file_name}")
            return pd.DataFrame()

        ttl_data = h5["bonsai/ttl_data"]
        ttl_timestamps = h5["bonsai/ttl_timestamps"][()]

        ttl_timestamps = np.array([
            x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in ttl_timestamps
        ])

        ttl_t = pd.to_datetime(pd.Series(ttl_timestamps), errors="coerce")

        # Align TTL timestamps to the same session start as the runtime table.
        t0 = runtime_file["t"].min()
        ttl_time_s = (ttl_t - t0).dt.total_seconds()

        # Select only buffers in the plotted window.
        mask = (
            ttl_time_s.notna() &
            (ttl_time_s >= start_s) &
            (ttl_time_s <= end_s)
        )

        idx = np.where(mask.to_numpy())[0]

        if len(idx) == 0:
            return pd.DataFrame()

        rows = []

        for i in idx:
            arr = np.asarray(ttl_data[i], dtype=float)

            high_count = int(np.sum(arr >= TTL_HIGH_THRESHOLD))
            ttl_max = float(np.nanmax(arr)) if arr.size else np.nan
            ttl_mean = float(np.nanmean(arr)) if arr.size else np.nan
            ttl_high = high_count >= TTL_DEBOUNCE_SAMPLES

            rows.append({
                "ttl_buffer_index": int(i),
                "ttl_t": ttl_t.iloc[i],
                "time_s": float(ttl_time_s.iloc[i]),
                "plot_time_s": float(ttl_time_s.iloc[i] - start_s),
                "ttl_max": ttl_max,
                "ttl_mean": ttl_mean,
                "ttl_high_count": high_count,
                "ttl_high": ttl_high,
            })

    return pd.DataFrame(rows)


def add_reconstructed_success_latch(runtime_window):
    """
    Reconstruct the success criterion latch from the runtime table.

    The online script did not save trial_success directly. For these behavioural
    recordings, success was position-based. Therefore, the relevant latch can be
    reconstructed as:
        ACTIVE and abs(motor_pos - active_target) <= POSITION_TOLERANCE
    """
    rt = runtime_window.copy()

    motor_pos = pd.to_numeric(rt["motor_pos"], errors="coerce")

    if "active_target" in rt.columns:
        active_target = pd.to_numeric(rt["active_target"], errors="coerce").fillna(0)
    else:
        active_target = 0

    is_active = rt["trial_state"].astype(str).eq("ACTIVE")

    rt["success_zone_latch"] = (
        is_active &
        ((motor_pos - active_target).abs() <= POSITION_TOLERANCE)
    ).astype(int)

    return rt


def trial_success_event_times(trials_window):
    """
    Extract successful trial-end times from the trial table.
    """
    if trials_window.empty or "success" not in trials_window.columns:
        return pd.Series(dtype=float)

    success = trials_window["success"].astype(str).str.lower().isin(["true", "1", "yes"])

    if "end_plot_s" in trials_window.columns:
        return trials_window.loc[success, "end_plot_s"].dropna()

    return pd.Series(dtype=float)


def contiguous_state_segments(df):
    """
    Return continuous state segments without visual gaps.

    The previous version ended each coloured span at the last sample of that
    state. Because runtime samples are discrete, this can leave white gaps
    between states. This version extends each segment until the start of the
    next segment.
    """
    d = df[["plot_time_s", "trial_state"]].dropna().copy()
    if d.empty:
        return []

    d = d.sort_values("plot_time_s").reset_index(drop=True)

    change_id = (d["trial_state"] != d["trial_state"].shift()).cumsum()

    raw_segments = []
    for _, sub in d.groupby(change_id):
        state = str(sub["trial_state"].iloc[0])
        start = float(sub["plot_time_s"].iloc[0])
        raw_segments.append([start, state])

    segments = []
    for i, (start, state) in enumerate(raw_segments):
        if i < len(raw_segments) - 1:
            end = raw_segments[i + 1][0]
        else:
            end = float(d["plot_time_s"].max())

        if end <= start:
            end = start + 1e-6

        segments.append((start, end, state))

    return segments


def add_state_background(ax, runtime_window, alpha=0.20):
    for start, end, state in contiguous_state_segments(runtime_window):
        ax.axvspan(
            start,
            end,
            color=STATE_COLORS.get(state, "white"),
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def reward_event_times(runtime_window):
    """
    Detect reward-delivery events from the reward_delivered latch in the
    runtime table. This detects rising edges in the selected window.
    """
    if runtime_window.empty or "reward_delivered" not in runtime_window.columns:
        return pd.Series(dtype=float)

    r = pd.to_numeric(runtime_window["reward_delivered"], errors="coerce").fillna(0).astype(int)
    prev = r.shift(1).fillna(0).astype(int)

    events = runtime_window.loc[(r == 1) & (prev == 0), "plot_time_s"]

    return events


def choose_example_window(runtime, trials, ttl):
    """
    Automatically choose a readable example window.

    Priority:
    1. Manual file/window if provided.
    2. Session with active TTL event, if available.
    3. First successful trial.
    4. First session.
    """
    if MANUAL_FILE_NAME is not None:
        file_name = MANUAL_FILE_NAME
        rt_file = runtime[runtime["file_name"] == file_name].copy()

        if rt_file.empty:
            available = sorted(runtime["file_name"].dropna().unique())
            raise ValueError(
                f"MANUAL_FILE_NAME not found: {file_name}\n"
                f"Available examples include:\n" +
                "\n".join(available[:10])
            )

        if MANUAL_WINDOW_START_S is None:
            start_s = float(rt_file["time_s"].min())
        else:
            start_s = float(MANUAL_WINDOW_START_S)

        return file_name, start_s, start_s + MANUAL_WINDOW_DURATION_S

    if PREFER_TTL_EXAMPLE and not ttl.empty and "is_active_ttl_event" in ttl.columns:
        ttl_active = ttl[ttl["is_active_ttl_event"] == True].copy()

        if not ttl_active.empty:
            file_name = ttl_active["file_name"].iloc[0]

            if "time_s" in ttl_active.columns and pd.notna(ttl_active["time_s"].iloc[0]):
                event_time = float(ttl_active["time_s"].iloc[0])
            else:
                rt_file = runtime[runtime["file_name"] == file_name]
                t0 = rt_file["t"].min()
                event_time = (ttl_active["ttl_t"].iloc[0] - t0).total_seconds()

            start_s = max(0.0, event_time - 60.0)
            end_s = start_s + MANUAL_WINDOW_DURATION_S
            return file_name, start_s, end_s

    if "success" in trials.columns:
        successful = trials[trials["success"] == True].copy()
    else:
        successful = pd.DataFrame()

    if not successful.empty:
        row = successful.iloc[0]
        file_name = row["file_name"]
        active_start = row["active_start_t"]

        rt_file = runtime[runtime["file_name"] == file_name].copy()
        if not rt_file.empty and pd.notna(active_start):
            t0 = rt_file["t"].min()
            active_start_s = (active_start - t0).total_seconds()
            start_s = max(0.0, active_start_s - 30.0)
            end_s = start_s + MANUAL_WINDOW_DURATION_S
            return file_name, start_s, end_s

    file_name = runtime["file_name"].iloc[0]
    start_s = float(runtime[runtime["file_name"] == file_name]["time_s"].min())
    return file_name, start_s, start_s + MANUAL_WINDOW_DURATION_S


def prepare_window(runtime, steps, trials, ttl, file_name, start_s, end_s):
    rt = runtime[
        (runtime["file_name"] == file_name) &
        (runtime["time_s"] >= start_s) &
        (runtime["time_s"] <= end_s)
    ].copy()

    st = steps[
        (steps["file_name"] == file_name) &
        (steps["time_s"] >= start_s) &
        (steps["time_s"] <= end_s)
    ].copy()

    tr = trials[trials["file_name"] == file_name].copy()

    if "active_start_t" in tr.columns and not rt.empty:
        # Use exact trial timestamps to select trials overlapping the window.
        rt_file = runtime[runtime["file_name"] == file_name]
        t0 = rt_file["t"].min()

        tr["active_start_s"] = (tr["active_start_t"] - t0).dt.total_seconds()
        tr["end_s"] = (tr["end_t"] - t0).dt.total_seconds()

        tr = tr[
            (tr["end_s"] >= start_s) &
            (tr["active_start_s"] <= end_s)
        ].copy()

    if not ttl.empty:
        temp = ttl[ttl["file_name"] == file_name].copy()

        if "time_s" not in temp.columns or temp["time_s"].isna().all():
            rt_file = runtime[runtime["file_name"] == file_name]
            t0 = rt_file["t"].min()
            temp["time_s"] = (temp["ttl_t"] - t0).dt.total_seconds()

        te = temp[
            (temp["time_s"] >= start_s) &
            (temp["time_s"] <= end_s)
        ].copy()
    else:
        te = pd.DataFrame()

    for df in [rt, st, tr, te]:
        if not df.empty and "time_s" in df.columns:
            df["plot_time_s"] = df["time_s"] - start_s

    if not tr.empty and "active_start_s" in tr.columns:
        tr["active_start_plot_s"] = tr["active_start_s"] - start_s
        tr["end_plot_s"] = tr["end_s"] - start_s

    return rt, st, tr, te


# ============================================================
# ANALYSIS SUMMARY
# ============================================================

def calculate_window_summary(file_name, start_s, end_s, rt, st, tr, te):
    active_steps = st[st["is_active_encoder_step"] == True].copy() if "is_active_encoder_step" in st.columns else st.copy()
    valid_steps = active_steps[active_steps["valid_discrete_step"] == True].copy() if "valid_discrete_step" in active_steps.columns else active_steps.copy()

    n_steps = len(valid_steps)
    n_forward = int((valid_steps["step_dir"] > 0).sum()) if n_steps else 0
    n_backward = int((valid_steps["step_dir"] < 0).sum()) if n_steps else 0

    n_toward = int(valid_steps["toward_target"].sum()) if n_steps and "toward_target" in valid_steps.columns else 0
    n_away = int(valid_steps["away_from_target"].sum()) if n_steps and "away_from_target" in valid_steps.columns else 0
    n_other = n_steps - n_toward - n_away

    reward_events = reward_event_times(rt)
    n_reward_events = len(reward_events)

    if not te.empty and "is_active_ttl_event" in te.columns:
        n_ttl_events = len(te)
        n_ttl_active = int(te["is_active_ttl_event"].sum())
        n_ttl_nonactive = n_ttl_events - n_ttl_active
    else:
        n_ttl_events = len(te)
        n_ttl_active = 0
        n_ttl_nonactive = n_ttl_events

    if not tr.empty and "success" in tr.columns:
        n_trials = len(tr)
        n_success = int(tr["success"].sum())
        n_timeout = int(tr["timeout"].sum()) if "timeout" in tr.columns else 0
    else:
        n_trials = 0
        n_success = 0
        n_timeout = 0

    if not rt.empty and "motor_pos" in rt.columns:
        motor_min = float(pd.to_numeric(rt["motor_pos"], errors="coerce").min())
        motor_max = float(pd.to_numeric(rt["motor_pos"], errors="coerce").max())
        runtime_samples = len(rt)
    else:
        motor_min = np.nan
        motor_max = np.nan
        runtime_samples = 0

    if not rt.empty:
        state_counts = rt["trial_state"].value_counts().to_dict()
    else:
        state_counts = {}

    summary = {
        "file_name": file_name,
        "window_start_s": start_s,
        "window_end_s": end_s,
        "window_duration_s": end_s - start_s,
        "runtime_samples": runtime_samples,
        "n_trials_overlapping_window": n_trials,
        "n_success_trials_overlapping_window": n_success,
        "n_timeout_trials_overlapping_window": n_timeout,
        "n_active_encoder_steps": n_steps,
        "n_forward_steps": n_forward,
        "n_backward_steps": n_backward,
        "forward_percent": 100 * n_forward / n_steps if n_steps else np.nan,
        "backward_percent": 100 * n_backward / n_steps if n_steps else np.nan,
        "n_toward_target_steps": n_toward,
        "n_away_from_target_steps": n_away,
        "n_other_steps": n_other,
        "toward_target_percent": 100 * n_toward / n_steps if n_steps else np.nan,
        "away_from_target_percent": 100 * n_away / n_steps if n_steps else np.nan,
        "n_ttl_events": n_ttl_events,
        "n_ttl_events_active": n_ttl_active,
        "n_ttl_events_nonactive": n_ttl_nonactive,
        "n_reward_events": n_reward_events,
        "motor_position_min": motor_min,
        "motor_position_max": motor_max,
        "n_rest_runtime_samples": int(state_counts.get("REST", 0)),
        "n_positioning_runtime_samples": int(state_counts.get("POSITIONING", 0)),
        "n_active_runtime_samples": int(state_counts.get("ACTIVE", 0)),
    }

    return pd.DataFrame([summary])


def print_window_summary(summary_df):
    if summary_df.empty:
        print("[WARNING] Empty summary.")
        return

    m = summary_df.iloc[0]

    print("\n================ BEHAVIOURAL TASK EXECUTION WINDOW SUMMARY ================\n")
    print(f"Dataset: {m['file_name']}")
    print(f"Window: {m['window_start_s']:.1f} to {m['window_end_s']:.1f} s ({m['window_duration_s']:.1f} s)")
    print(f"Runtime samples: {int(m['runtime_samples'])}")

    print(
        f"Trials overlapping window: {int(m['n_trials_overlapping_window'])} | "
        f"{int(m['n_success_trials_overlapping_window'])} success, "
        f"{int(m['n_timeout_trials_overlapping_window'])} timeout"
    )

    print(
        f"Runtime state samples: "
        f"{int(m['n_rest_runtime_samples'])} rest, "
        f"{int(m['n_positioning_runtime_samples'])} positioning, "
        f"{int(m['n_active_runtime_samples'])} active"
    )

    print(
        f"Motor range in window: "
        f"{m['motor_position_min']:.0f} to {m['motor_position_max']:.0f} steps"
    )

    print(
        f"Active encoder steps: {int(m['n_active_encoder_steps'])} | "
        f"{int(m['n_forward_steps'])} forward ({m['forward_percent']:.1f}%), "
        f"{int(m['n_backward_steps'])} backward ({m['backward_percent']:.1f}%)"
    )

    print(
        f"Target-directed classification: "
        f"{int(m['n_toward_target_steps'])} toward target ({m['toward_target_percent']:.1f}%), "
        f"{int(m['n_away_from_target_steps'])} away from target ({m['away_from_target_percent']:.1f}%), "
        f"{int(m['n_other_steps'])} other"
    )

    print(
        f"TTL events: {int(m['n_ttl_events'])} total | "
        f"{int(m['n_ttl_events_active'])} during ACTIVE, "
        f"{int(m['n_ttl_events_nonactive'])} outside ACTIVE"
    )

    print(f"Reward events reconstructed from runtime latch: {int(m['n_reward_events'])}")

    print("\n============================================================================\n")


# ============================================================
# FIGURE
# ============================================================

def make_figure():
    runtime, steps, trials, ttl = load_tables()

    file_name, start_s, end_s = choose_example_window(runtime, trials, ttl)
    rt, st, tr, te = prepare_window(runtime, steps, trials, ttl, file_name, start_s, end_s)

    # Add reconstructed success-zone latch.
    rt = add_reconstructed_success_latch(rt)

    # Load compact raw TTL buffer trace directly from the selected HDF5 file.
    runtime_file = runtime[runtime["file_name"] == file_name].copy()
    raw_ttl = load_raw_ttl_trace_from_h5(
        file_name=file_name,
        start_s=start_s,
        end_s=end_s,
        runtime_file=runtime_file,
    )

    if rt.empty:
        raise ValueError(
            "Selected runtime window is empty. "
            "Try setting MANUAL_FILE_NAME and MANUAL_WINDOW_START_S."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_df = calculate_window_summary(file_name, start_s, end_s, rt, st, tr, te)
    print_window_summary(summary_df)

    summary_path = OUTPUT_DIR / f"{FIGURE_BASENAME}_window_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[SAVED] {summary_path}")

    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(13.4, 7.8),
        gridspec_kw={
            "height_ratios": [0.78, 1.45, 0.95, 0.85],
            "hspace": 0.40,
        },
        sharex=False,
    )

    ax_state, ax_motor, ax_summary, ax_ttl = axes

    fig.suptitle(
        "Behavioural task execution during rotary encoder control",
        x=0.11,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Trial state
    # ------------------------------------------------------------
    add_state_background(ax_state, rt, alpha=0.75)

    state_y = rt["trial_state"].map(STATE_TO_Y)

    ax_state.step(
        rt["plot_time_s"],
        state_y,
        where="post",
        color="black",
        linewidth=1.0,
        zorder=5,
    )

    ax_state.set_yticks(list(STATE_TO_Y.values()))
    ax_state.set_yticklabels(list(STATE_TO_Y.keys()))
    ax_state.set_ylabel("State")
    ax_state.set_title("Trial-state progression", loc="left")

    state_handles = [
        Patch(facecolor=STATE_COLORS[state], edgecolor="none", label=state)
        for state in STATE_ORDER
    ]

    ax_state.legend(
        handles=state_handles,
        loc="upper right",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(1.0, 1.33),
        borderaxespad=0,
    )

    add_panel_label(ax_state, "A")
    clean_axis(ax_state)

    # ------------------------------------------------------------
    # B. Motor position with coloured forward/backward steps
    # ------------------------------------------------------------
    add_state_background(ax_motor, rt, alpha=0.10)
    
    ax_motor.axhspan(
        -MAX_TRAVEL_STEPS,
        MAX_TRAVEL_STEPS,
        color=COLOR_TRAVEL_REGION,
        alpha=0.28,
        zorder=1,
        label="Travel region",
    )

    ax_motor.plot(
        rt["plot_time_s"],
        rt["motor_pos"],
        color=COLOR_MOTOR,
        linewidth=1.15,
        label="Motor position",
        zorder=4,
    )

    ax_motor.axhline(
        0,
        color=COLOR_TARGET,
        linestyle="--",
        linewidth=1.0,
        label="Target position",
        zorder=3,
    )

    if not st.empty:
        active_steps = st[st["is_active_encoder_step"] == True].copy() if "is_active_encoder_step" in st.columns else st.copy()

        forward_steps = active_steps[active_steps["step_dir"] > 0]
        backward_steps = active_steps[active_steps["step_dir"] < 0]

        ax_motor.scatter(
            forward_steps["plot_time_s"],
            forward_steps["step_pos"],
            s=34,
            marker="^",
            facecolor=COLOR_FORWARD,
            edgecolor="white",
            linewidth=0.45,
            zorder=7,
            label="Forward step",
        )

        ax_motor.scatter(
            backward_steps["plot_time_s"],
            backward_steps["step_pos"],
            s=34,
            marker="v",
            facecolor=COLOR_BACKWARD,
            edgecolor="white",
            linewidth=0.45,
            zorder=7,
            label="Backward step",
        )

    ax_motor.set_ylabel("Position\n(steps)")
    ax_motor.set_ylim(-MAX_TRAVEL_STEPS - 5, MAX_TRAVEL_STEPS + 5)
    ax_motor.set_title("Encoder-driven stage movement", loc="left")
    ax_motor.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.00),
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.90,
        ncol=1,
        fontsize=7.8,
        handlelength=1.6,
        columnspacing=0.9,
        borderaxespad=0,
    )
    add_panel_label(ax_motor, "B")
    clean_axis(ax_motor)

    # ------------------------------------------------------------
    # C. Movement summary
    # ------------------------------------------------------------
    m = summary_df.iloc[0]

    categories = ["Forward\nsteps", "Backward\nsteps", "Toward\ntarget", "Away from\ntarget"]
    values = [
        m["forward_percent"],
        m["backward_percent"],
        m["toward_target_percent"],
        m["away_from_target_percent"],
    ]
    colors = [COLOR_FORWARD, COLOR_BACKWARD, COLOR_TOWARD, COLOR_AWAY]

    x = np.arange(len(categories))

    bars = ax_summary.bar(
        x,
        values,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        width=0.62,
        zorder=4,
    )

    for bar, value in zip(bars, values):
        if np.isfinite(value):
            ax_summary.text(
                bar.get_x() + bar.get_width() / 2,
                min(value + 3, 98),
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    # Horizontal 50% reference line.
    ax_summary.axhline(
        50,
        color="0.45",
        linestyle=":",
        linewidth=0.9,
        zorder=2,
    )

    # Vertical separator between the two summaries:
    # bars 0 and 1 = motor direction, bars 2 and 3 = task relevance.
    ax_summary.axvline(
        1.5,
        color="0.72",
        linestyle="-",
        linewidth=0.8,
        zorder=1,
    )

    # Group labels above the two pairs of bars.
    # x=0.5 is centered above bars 0 and 1.
    # x=2.5 is centered above bars 2 and 3.
    ax_summary.text(
        0.5,
        101,
        "Motor direction",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="0.25",
    )

    ax_summary.text(
        2.5,
        101,
        "Task relevance",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="0.25",
    )

    ax_summary.set_xticks(x)
    ax_summary.set_xticklabels(categories)
    ax_summary.tick_params(axis="x", rotation=0)
    ax_summary.set_ylim(0, 112)
    ax_summary.set_ylabel("Step fraction (%)")
    ax_summary.set_title("Movement-direction summary in selected window", loc="left")
    summary_text = (
        f"Active encoder steps: {int(m['n_active_encoder_steps'])}\n"
        f"TTL events: {int(m['n_ttl_events'])}\n"
        f"Reward events: {int(m['n_reward_events'])}"
    )

    ax_summary.text(
        0.99,
        0.93,
        summary_text,
        transform=ax_summary.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(facecolor="white", edgecolor="0.8", alpha=0.95, pad=3),
    )

    add_panel_label(ax_summary, "C")
    clean_axis(ax_summary)

    # ------------------------------------------------------------
    # D. Raw TTL trace, success events, and reward events
    # ------------------------------------------------------------
    ax_ttl.set_title("TTL signal, successful trial ends, and reward delivery", loc="left")

    # ------------------------------------------------------------
    # Raw TTL high trace
    # ------------------------------------------------------------
    if not raw_ttl.empty:
        ttl_binary = raw_ttl["ttl_high"].astype(int)

        ax_ttl.step(
            raw_ttl["plot_time_s"],
            ttl_binary * 0.60,
            where="post",
            color=COLOR_TTL_ACTIVE,
            linewidth=1.35,
            label="Raw TTL high",
            zorder=4,
        )
    else:
        ax_ttl.text(
            0.02,
            0.60,
            "Raw TTL data not available in selected file/window",
            transform=ax_ttl.transAxes,
            ha="left",
            va="center",
            fontsize=8.5,
            color="0.35",
        )

    # ------------------------------------------------------------
    # Reward delivery events
    # ------------------------------------------------------------
    reward_events = reward_event_times(rt)

    if len(reward_events) > 0:
        ax_ttl.scatter(
            reward_events,
            np.ones(len(reward_events)) * 1.00,
            marker="o",
            s=46,
            color=COLOR_REWARD,
            edgecolor="black",
            linewidth=0.4,
            label="Reward event",
            zorder=7,
        )

    # ------------------------------------------------------------
    # Successful trial-end events
    # ------------------------------------------------------------
    success_events = trial_success_event_times(tr)

    if len(success_events) > 0:
        ax_ttl.scatter(
            success_events,
            np.ones(len(success_events)) * 0.82,
            marker="|",
            s=120,
            color=COLOR_TOWARD,
            edgecolor="black",
            linewidth=1.5,
            label="Successful trial end",
            zorder=8,
        )

    # ------------------------------------------------------------
    # Axis styling
    # ------------------------------------------------------------
    ax_ttl.set_ylim(-0.08, 1.15)
    ax_ttl.set_yticks([0.60, 0.82, 1.00])
    ax_ttl.set_yticklabels(["TTL high", "Success", "Reward"])
    ax_ttl.set_ylabel("Event / signal")
    ax_ttl.set_xlabel("Time from selected window start (s)")

    ax_ttl.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.00),
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.95,
        ncol=1,
        fontsize=7.5,
        handlelength=1.6,
        columnspacing=0.9,
        borderaxespad=0,
    )

    add_panel_label(ax_ttl, "D")
    clean_axis(ax_ttl)

    # Only the time-resolved panels use the selected time window.
    for ax in [ax_state, ax_motor, ax_ttl]:
        ax.set_xlim(0, end_s - start_s)

    fig.subplots_adjust(
        left=0.11,
        right=0.84,
        top=0.92,
        bottom=0.08,
        hspace=0.44,
    )

    png_path = OUTPUT_DIR / f"{FIGURE_BASENAME}.png"
    pdf_path = OUTPUT_DIR / f"{FIGURE_BASENAME}.pdf"

    fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    print(f"[SAVED] {png_path}")
    print(f"[SAVED] {pdf_path}")

    plt.show()


if __name__ == "__main__":
    make_figure()