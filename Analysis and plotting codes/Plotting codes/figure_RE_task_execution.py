"""
Figure: Behavioural task execution and encoder-driven interaction.

This script creates a multi-panel example figure from the behavioural tables.

The figure shows:
A. Trial-state timeline for a short experiment window.
B. Motor position during the same window.
C. Encoder-driven motor step events.
D. TTL lick events, if available.

The goal is to show that the behavioural task ran as an integrated closed-loop
system: trial states, encoder-driven stage movement, and TTL detection could be
logged and aligned in time.

Input tables:
- behaviour_runtime_ticks.csv
- behaviour_steps.csv
- behaviour_trials.csv
- behaviour_ttl_events.csv

Output:
- PNG and PDF figure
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

TABLE_DIR = Path(
    os.getenv(
        "RE_ANALYSIS_TABLE_DIR",
        "./data/re_analysis/analysis_tables"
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
    "figure_behaviour_task_execution_example"
)

SAVE_DPI = 600

# The script automatically chooses an example window.
# Set these manually if you want a specific session/window.
MANUAL_FILE_NAME = os.getenv("RE_TASK_EXECUTION_MANUAL_FILE_NAME", "example_recording.h5")
MANUAL_WINDOW_START_S = int(os.getenv("RE_TASK_EXECUTION_MANUAL_WINDOW_START_S", 20))
MANUAL_WINDOW_DURATION_S = int(os.getenv("RE_TASK_EXECUTION_MANUAL_WINDOW_DURATION_S", 140))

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
    "REST": "#eeeeee",
    "POSITIONING": "#fff1b8",
    "ACTIVE": "#dff2df",
    "CALIBRATING": "#dceaf7",
}

STATE_ORDER = ["REST", "POSITIONING", "ACTIVE"]
STATE_TO_Y = {state: i for i, state in enumerate(STATE_ORDER)}

COLOR_MOTOR = "black"
COLOR_STEP_TOWARD = "#238b45"
COLOR_STEP_AWAY = "#9e2f2f"
COLOR_STEP_OTHER = "#636363"
COLOR_TTL = "#54278f"


# ============================================================
# HELPERS
# ============================================================

def load_tables():
    runtime = pd.read_csv(TABLE_DIR / "behaviour_runtime_ticks.csv")
    steps = pd.read_csv(TABLE_DIR / "behaviour_steps.csv")
    trials = pd.read_csv(TABLE_DIR / "behaviour_trials.csv")

    ttl_path = TABLE_DIR / "behaviour_ttl_events.csv"
    if ttl_path.exists():
        ttl = pd.read_csv(ttl_path)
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

    return runtime, steps, trials, ttl


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="0.86", linewidth=0.45)
    ax.grid(True, axis="x", color="0.93", linewidth=0.35)


def add_panel_label(ax, label):
    ax.text(
        0.005,
        0.93,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
        zorder=30,
    )


def contiguous_state_segments(df):
    d = df[["plot_time_s", "trial_state"]].dropna().copy()
    if d.empty:
        return []

    change_id = (d["trial_state"] != d["trial_state"].shift()).cumsum()

    segments = []
    for _, sub in d.groupby(change_id):
        state = str(sub["trial_state"].iloc[0])
        start = float(sub["plot_time_s"].iloc[0])
        end = float(sub["plot_time_s"].iloc[-1])
        if end <= start:
            end = start + 1e-6
        segments.append((start, end, state))

    return segments


def add_state_background(ax, runtime_window, alpha=0.25):
    for start, end, state in contiguous_state_segments(runtime_window):
        ax.axvspan(
            start,
            end,
            color=STATE_COLORS.get(state, "white"),
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def choose_example_window(runtime, trials, ttl):
    """
    Automatically choose a readable example window.

    Priority:
    1. Session with active TTL event, if available.
    2. First successful trial with motor steps.
    3. First session.
    """
    if MANUAL_FILE_NAME is not None:
        file_name = MANUAL_FILE_NAME
        rt_file = runtime[runtime["file_name"] == file_name].copy()
        if rt_file.empty:
            raise ValueError(f"MANUAL_FILE_NAME not found in runtime table: {file_name}")

        if MANUAL_WINDOW_START_S is None:
            start_s = float(rt_file["time_s"].min())
        else:
            start_s = float(MANUAL_WINDOW_START_S)

        return file_name, start_s, start_s + MANUAL_WINDOW_DURATION_S

    if PREFER_TTL_EXAMPLE and not ttl.empty and "is_active_ttl_event" in ttl.columns:
        ttl_active = ttl[ttl["is_active_ttl_event"] == True].copy()
        if not ttl_active.empty:
            file_name = ttl_active["file_name"].iloc[0]
            event_time = float(ttl_active["time_s"].iloc[0]) if "time_s" in ttl_active.columns else np.nan

            if not np.isfinite(event_time):
                rt_file = runtime[runtime["file_name"] == file_name]
                event_time = float(rt_file["time_s"].median())

            start_s = max(0.0, event_time - 60.0)
            end_s = start_s + MANUAL_WINDOW_DURATION_S
            return file_name, start_s, end_s

    successful = trials[trials["success"] == True].copy()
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


def prepare_window(runtime, steps, ttl, file_name, start_s, end_s):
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

    if not ttl.empty and "time_s" in ttl.columns:
        te = ttl[
            (ttl["file_name"] == file_name) &
            (ttl["time_s"] >= start_s) &
            (ttl["time_s"] <= end_s)
        ].copy()
    elif not ttl.empty and "ttl_t" in ttl.columns:
        rt_file = runtime[runtime["file_name"] == file_name]
        t0 = rt_file["t"].min()
        temp = ttl[ttl["file_name"] == file_name].copy()
        temp["time_s"] = (temp["ttl_t"] - t0).dt.total_seconds()
        te = temp[
            (temp["time_s"] >= start_s) &
            (temp["time_s"] <= end_s)
        ].copy()
    else:
        te = pd.DataFrame()

    for df in [rt, st, te]:
        if not df.empty and "time_s" in df.columns:
            df["plot_time_s"] = df["time_s"] - start_s

    return rt, st, te


# ============================================================
# FIGURE
# ============================================================

def make_figure():
    runtime, steps, trials, ttl = load_tables()

    file_name, start_s, end_s = choose_example_window(runtime, trials, ttl)
    rt, st, te = prepare_window(runtime, steps, ttl, file_name, start_s, end_s)

    if rt.empty:
        raise ValueError("Selected runtime window is empty. Try setting MANUAL_FILE_NAME and MANUAL_WINDOW_START_S.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSelected example window")
    print(f"File: {file_name}")
    print(f"Window: {start_s:.1f} to {end_s:.1f} s")
    print(f"Runtime ticks: {len(rt)}")
    print(f"Motor steps: {len(st)}")
    print(f"TTL events: {len(te)}")

    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(11.2, 7.4),
        gridspec_kw={
            "height_ratios": [0.8, 1.35, 0.8, 0.7],
            "hspace": 0.30,
        },
        sharex=True,
    )

    ax_state, ax_motor, ax_steps, ax_ttl = axes

    fig.suptitle(
        "Behavioural task execution during rotary encoder control",
        x=0.13,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Trial state
    # ------------------------------------------------------------
    add_state_background(ax_state, rt, alpha=0.85)

    state_y = rt["trial_state"].map(STATE_TO_Y)
    ax_state.step(
        rt["plot_time_s"],
        state_y,
        where="post",
        color="black",
        linewidth=0.9,
        zorder=5,
    )

    ax_state.set_yticks(list(STATE_TO_Y.values()))
    ax_state.set_yticklabels(list(STATE_TO_Y.keys()))
    ax_state.set_ylabel("State")
    ax_state.set_title("Trial-state progression", loc="left")
    add_panel_label(ax_state, "A")
    clean_axis(ax_state)

    state_handles = [
        Patch(facecolor=STATE_COLORS[state], edgecolor="none", label=state)
        for state in STATE_ORDER
    ]
    ax_state.legend(
        handles=state_handles,
        loc="upper right",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(1.0, 1.32),
        borderaxespad=0,
    )

    # ------------------------------------------------------------
    # B. Motor position
    # ------------------------------------------------------------
    add_state_background(ax_motor, rt, alpha=0.18)

    ax_motor.plot(
        rt["plot_time_s"],
        rt["motor_pos"],
        color=COLOR_MOTOR,
        linewidth=1.0,
        label="Motor position",
        zorder=4,
    )

    ax_motor.axhline(0, color="0.35", linestyle=":", linewidth=0.9, label="Target position")
    ax_motor.axhline(MAX_TRAVEL_STEPS, color="0.55", linestyle=":", linewidth=0.8, label="Travel limit")
    ax_motor.axhline(-MAX_TRAVEL_STEPS, color="0.55", linestyle=":", linewidth=0.8)

    if not st.empty:
        active_steps = st[st["is_active_encoder_step"] == True].copy() if "is_active_encoder_step" in st.columns else st.copy()
        ax_motor.scatter(
            active_steps["plot_time_s"],
            active_steps["step_pos"],
            s=14,
            color="white",
            edgecolor="black",
            linewidth=0.45,
            zorder=6,
            label="Encoder step event",
        )

    ax_motor.set_ylabel("Position\n(steps)")
    ax_motor.set_ylim(-MAX_TRAVEL_STEPS - 2, MAX_TRAVEL_STEPS + 2)
    ax_motor.set_title("Encoder-driven stage movement", loc="left")
    ax_motor.legend(loc="upper right", frameon=False, ncol=3)
    add_panel_label(ax_motor, "B")
    clean_axis(ax_motor)

    # ------------------------------------------------------------
    # C. Step directionality
    # ------------------------------------------------------------
    if not st.empty:
        active = st[st["is_active_encoder_step"] == True].copy() if "is_active_encoder_step" in st.columns else st.copy()

        toward = active[active["toward_target"] == True]
        away = active[active["away_from_target"] == True]
        other = active[
            (active["toward_target"] != True) &
            (active["away_from_target"] != True)
        ]

        ax_steps.scatter(
            toward["plot_time_s"],
            np.ones(len(toward)),
            marker="|",
            s=110,
            linewidth=1.4,
            color=COLOR_STEP_TOWARD,
            label="Toward target",
            zorder=5,
        )
        ax_steps.scatter(
            away["plot_time_s"],
            np.ones(len(away)) * 0.85,
            marker="|",
            s=110,
            linewidth=1.4,
            color=COLOR_STEP_AWAY,
            label="Away from target",
            zorder=5,
        )
        ax_steps.scatter(
            other["plot_time_s"],
            np.ones(len(other)) * 0.70,
            marker="|",
            s=90,
            linewidth=1.1,
            color=COLOR_STEP_OTHER,
            label="Other",
            zorder=5,
        )

        n_toward = int(toward.shape[0])
        n_active = int(active.shape[0])
        frac = 100 * n_toward / n_active if n_active else np.nan

        ax_steps.text(
            0.99,
            0.88,
            f"{n_toward}/{n_active} active steps toward target ({frac:.1f}%)",
            transform=ax_steps.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="0.8", alpha=0.9, pad=3),
        )

    else:
        ax_steps.text(
            0.5,
            0.5,
            "No motor steps in selected window",
            transform=ax_steps.transAxes,
            ha="center",
            va="center",
            color="0.35",
        )

    ax_steps.set_ylim(0.55, 1.2)
    ax_steps.set_yticks([])
    ax_steps.set_ylabel("Step\nevents")
    ax_steps.set_title("Direction of encoder-driven motor steps", loc="left")
    ax_steps.legend(loc="upper left", frameon=False, ncol=3)
    add_panel_label(ax_steps, "C")
    clean_axis(ax_steps)

    # ------------------------------------------------------------
    # D. TTL events
    # ------------------------------------------------------------
    if not te.empty:
        active_ttl = te[te["is_active_ttl_event"] == True].copy() if "is_active_ttl_event" in te.columns else te.copy()
        nonactive_ttl = te[te["is_active_ttl_event"] != True].copy() if "is_active_ttl_event" in te.columns else pd.DataFrame()

        ax_ttl.scatter(
            active_ttl["plot_time_s"],
            np.ones(len(active_ttl)),
            marker="|",
            s=160,
            linewidth=1.6,
            color=COLOR_TTL,
            label="TTL event during ACTIVE",
            zorder=5,
        )

        if not nonactive_ttl.empty:
            ax_ttl.scatter(
                nonactive_ttl["plot_time_s"],
                np.ones(len(nonactive_ttl)) * 0.8,
                marker="|",
                s=110,
                linewidth=1.2,
                color="0.55",
                label="TTL event outside ACTIVE",
                zorder=5,
            )

        ax_ttl.legend(loc="upper right", frameon=False)
    else:
        ax_ttl.text(
            0.5,
            0.5,
            "No TTL events in selected window",
            transform=ax_ttl.transAxes,
            ha="center",
            va="center",
            color="0.35",
        )

    ax_ttl.set_ylim(0.55, 1.25)
    ax_ttl.set_yticks([])
    ax_ttl.set_ylabel("TTL")
    ax_ttl.set_xlabel("Time from selected window start (s)")
    ax_ttl.set_title("TTL lick-event detection", loc="left")
    add_panel_label(ax_ttl, "D")
    clean_axis(ax_ttl)

    ax_ttl.set_xlim(0, end_s - start_s)

    fig.subplots_adjust(
        left=0.13,
        right=0.96,
        top=0.92,
        bottom=0.08,
        hspace=0.32,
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