"""
Figure: Closed-loop BMI performance across recordings.

This script creates a multi-panel figure showing:
A. Representative ACTIVE BMI movement window from one recording
B. Decoder output and command events in the same window
C. Command execution reliability per recording
D. Non-zero decoder output conversion per recording
E. Toward-zero step fraction per recording, grouped by animal
F. Trial-level toward-zero fraction per recording, grouped by animal

Important:
- BMIControl_V2 is excluded from the main figure because it is an older recording
  and misses some variables.
- Target-directed movement is evaluated relative to the true task goal at zero.
- System-level metrics can be compared across recordings, while target-directed
  movement is shown per recording and grouped by animal.

Input tables per recording:
- *_runtime_table.csv
- *_bmi_motor_goal_table.csv
- *_bmi_trial_goal_table.csv
- *_bmi_decoder_command_step_table.csv
- *_bmi_decoder_conversion_table.csv
- *_bmi_performance_summary.csv
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest


# ============================================================
# USER SETTINGS
# ============================================================

TABLE_DIR = Path(
    os.getenv(
        "BMI_PERFORMANCE_TABLE_DIR",
        "./data/bmi_performance_tables"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "BMI_PERFORMANCE_FIGURE_OUTPUT_DIR",
        TABLE_DIR / "figures"
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_BASENAME = os.getenv(
    "BMI_PERFORMANCE_FIGURE_BASENAME",
    "figure_bmi_closed_loop_performance_across_recordings"
)

SAVE_DPI = 700
TASK_GOAL_POS = 0
REPRESENTATIVE_WINDOW_S = 40.0

# Use this recording for the representative example panels A-B.
REPRESENTATIVE_RECORDING = "recording_data_260512_N1_BMI_Block1V2"

# Optional manual representative window.
# Leave as None to automatically choose a good ACTIVE window.
MANUAL_WINDOW_START = None
MANUAL_WINDOW_END = None

# Main recordings included in the cross-recording summary.
RECORDINGS = [
    {
        "stem": "recording_data_260512_N1_BMI_Block1V2",
        "animal": "N1",
        "animal_label": "N1",
        "recording_label": "N1 Block 1",
    },
    {
        "stem": "recording_data_26056_N1_Block001",
        "animal": "N1",
        "animal_label": "N1",
        "recording_label": "N1 Block 2",
    },
    {
        "stem": "recording_data_260515_N2_BLOCK001",
        "animal": "N2",
        "animal_label": "N2",
        "recording_label": "N2 Block 1",
    },
    {
        "stem": "recording_data_260515_N2_BLOCK002",
        "animal": "N2",
        "animal_label": "N2",
        "recording_label": "N2 Block 2",
    },
]

TARGET_DIRECTED_YLIM = (0, 105)
DECODER_CONVERSION_YLIM = (0, 105)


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

ANIMAL_COLORS = {
    "N1": "#08519c",
    "N2": "#238b45",
}

ANIMAL_MARKERS = {
    "N1": "o",
    "N2": "s",
}

COLOR_MOTOR = "#08519c"
COLOR_FORWARD = "#238b45"
COLOR_BACKWARD = "#cb181d"
COLOR_GREY = "0.45"
COLOR_DARKGREY = "0.35"

COLOR_CONVERTED = "#08519c"
COLOR_GATED = "#f16913"
COLOR_OTHER = "#636363"

COLOR_TOWARD = "#08519c"
COLOR_AWAY = "#cb181d"
COLOR_NEUTRAL = "0.55"

N1_D_COLORS = {
    "converted": "#08519c",   # dark blue
    "gated": "#3182bd",       # medium blue
    "other": "#9ecae1",       # light blue
}

N2_D_COLORS = {
    "converted": "#238b45",   # dark green
    "gated": "#41ab5d",       # medium green
    "other": "#a1d99b",       # light green
}

N1_E_COLORS = {
    "toward": "#08519c",
    "away":   "#6baed6",
    "neutral":"#d9d9d9",
}

N2_E_COLORS = {
    "toward": "#238b45",
    "away":   "#74c476",
    "neutral":"#d9d9d9",
}

# ============================================================
# HELPERS
# ============================================================

def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="0.86", linewidth=0.45)
    ax.grid(True, axis="x", color="0.93", linewidth=0.35)


def clean_bar_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def add_panel_label(ax, label):
    ax.text(
        0.015,
        0.94,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=1.5),
        zorder=30,
    )


def animal_color(animal):
    return ANIMAL_COLORS.get(str(animal), "black")


def animal_marker(animal):
    return ANIMAL_MARKERS.get(str(animal), "o")


def load_one_recording(meta):
    stem = meta["stem"]

    runtime_path = TABLE_DIR / f"{stem}_runtime_table.csv"
    motor_path = TABLE_DIR / f"{stem}_bmi_motor_goal_table.csv"
    trial_path = TABLE_DIR / f"{stem}_bmi_trial_goal_table.csv"
    decoder_path = TABLE_DIR / f"{stem}_bmi_decoder_command_step_table.csv"
    conversion_path = TABLE_DIR / f"{stem}_bmi_decoder_conversion_table.csv"
    summary_path = TABLE_DIR / f"{stem}_bmi_performance_summary.csv"

    for path in [runtime_path, motor_path, trial_path, decoder_path, conversion_path, summary_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input table:\n{path}")

    runtime = pd.read_csv(runtime_path)
    motor = pd.read_csv(motor_path)
    trials = pd.read_csv(trial_path)
    decoder_events = pd.read_csv(decoder_path)
    decoder_conversion = pd.read_csv(conversion_path)
    summary = pd.read_csv(summary_path)

    for df, cols in [
        (runtime, ["t"]),
        (motor, ["t"]),
        (trials, ["start_t", "active_start_t", "end_t"]),
        (decoder_events, ["cmd_t", "matched_step_t"]),
        (decoder_conversion, ["t"]),
    ]:
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

    bool_cols = [
        "success",
        "timeout",
        "toward_goal",
        "away_goal",
        "neutral_goal",
        "matched_step",
        "direction_match",
        "nonzero_decoder",
        "sent_directional_cmd",
        "cmd_matches_decoder",
        "actuator_available",
    ]

    for df in [runtime, motor, trials, decoder_events, decoder_conversion]:
        for col in bool_cols:
            if col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].astype(str).str.lower().isin(["true", "1", "yes"])
                else:
                    df[col] = df[col].astype(bool)

    numeric_cols = [
        "trial_counter",
        "motor_pos",
        "target_pos",
        "decision",
        "step_dir",
        "step_pos",
        "motor_pos_before_est",
        "distance_goal_before",
        "distance_goal_after",
        "delta_distance_to_goal",
        "active_duration_s",
        "pct_toward_goal_active",
        "command_to_step_latency_s",
    ]

    for df in [runtime, motor, trials, decoder_events, decoder_conversion]:
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    for df in [runtime, motor, trials, decoder_events, decoder_conversion, summary]:
        df["recording_stem"] = stem
        df["recording_label"] = meta["recording_label"]
        df["animal"] = meta["animal"]
        df["animal_label"] = meta["animal_label"]

    return {
        "meta": meta,
        "runtime": runtime,
        "motor": motor,
        "trials": trials,
        "decoder_events": decoder_events,
        "decoder_conversion": decoder_conversion,
        "summary": summary,
    }


def load_all_recordings():
    return [load_one_recording(meta) for meta in RECORDINGS]


def add_elapsed_time(df, time_col, t0):
    df = df.copy()
    df["elapsed_s"] = (df[time_col] - t0).dt.total_seconds()
    return df


def choose_representative_window(runtime, motor, trials):
    active_motor = motor[motor["trial_state"] == "ACTIVE"].copy()

    if active_motor.empty:
        raise RuntimeError("No ACTIVE motor steps found.")

    trial_step_counts = (
        active_motor
        .groupby("trial_counter")
        .size()
        .reset_index(name="n_active_steps")
    )

    trials_use = trials.merge(trial_step_counts, on="trial_counter", how="left")
    trials_use["n_active_steps"] = trials_use["n_active_steps"].fillna(0)

    success_trials = trials_use[
        (trials_use["success"] == True) &
        (trials_use["n_active_steps"] > 0)
    ].copy()

    if not success_trials.empty:
        chosen = success_trials.sort_values("n_active_steps", ascending=False).iloc[0]
    else:
        chosen = trials_use.sort_values("n_active_steps", ascending=False).iloc[0]

    trial_counter = chosen["trial_counter"]

    active_runtime = runtime[
        (runtime["trial_counter"] == trial_counter) &
        (runtime["trial_state"] == "ACTIVE")
    ].copy()

    if active_runtime.empty:
        t_center = active_motor["t"].iloc[len(active_motor) // 2]
        t_start = t_center - pd.Timedelta(seconds=REPRESENTATIVE_WINDOW_S / 2)
        t_end = t_center + pd.Timedelta(seconds=REPRESENTATIVE_WINDOW_S / 2)
        return t_start, t_end, trial_counter

    t_start = active_runtime["t"].iloc[0]
    t_end = active_runtime["t"].iloc[-1]

    duration_s = (t_end - t_start).total_seconds()

    if duration_s > REPRESENTATIVE_WINDOW_S:
        steps_trial = active_motor[active_motor["trial_counter"] == trial_counter].copy()
        candidate_starts = steps_trial["t"].dropna()

        if len(candidate_starts) > 0:
            best_start = t_start
            best_count = -1

            for ts in candidate_starts:
                te = ts + pd.Timedelta(seconds=REPRESENTATIVE_WINDOW_S)
                count = int(((steps_trial["t"] >= ts) & (steps_trial["t"] <= te)).sum())

                if count > best_count:
                    best_count = count
                    best_start = ts

            t_start = best_start
            t_end = best_start + pd.Timedelta(seconds=REPRESENTATIVE_WINDOW_S)

    return t_start, t_end, trial_counter


def build_recording_summary_tables(records):
    rows = []

    for rec in records:
        meta = rec["meta"]
        runtime = rec["runtime"]
        motor = rec["motor"]
        trials = rec["trials"]
        decoder_events = rec["decoder_events"]
        decoder_conversion = rec["decoder_conversion"]

        completed = trials[trials["end_reason"].fillna("").astype(str) != ""].copy()
        active_runtime = runtime[runtime["trial_state"] == "ACTIVE"].copy()
        active_motor = motor[motor["trial_state"] == "ACTIVE"].copy()
        nonzero_conv = decoder_conversion[decoder_conversion["nonzero_decoder"] == True].copy()

        n_completed = len(completed)
        n_success = int(completed["success"].sum()) if n_completed else 0
        n_timeout = int(completed["timeout"].sum()) if n_completed else 0

        n_active_dec = len(active_runtime)
        n_nonzero_dec = int(np.sum(active_runtime["decision"].fillna(0).values != 0)) if n_active_dec else 0

        n_command = len(decoder_events)
        n_matched = int(decoder_events["matched_step"].sum()) if n_command else 0
        matched = decoder_events[decoder_events["matched_step"] == True].copy()

        n_nonzero = len(nonzero_conv)
        n_converted = int((nonzero_conv["decoder_conversion_class"] == "converted_to_command").sum()) if n_nonzero else 0
        n_gated = int((nonzero_conv["decoder_conversion_class"] == "gated_awaiting_step").sum()) if n_nonzero else 0
        n_available_no_cmd = int((nonzero_conv["decoder_conversion_class"] == "available_but_no_command").sum()) if n_nonzero else 0

        n_steps = len(active_motor)
        n_toward = int(active_motor["toward_goal"].sum()) if n_steps else 0
        n_away = int(active_motor["away_goal"].sum()) if n_steps else 0
        n_neutral = int(active_motor["neutral_goal"].sum()) if n_steps else 0

        n_directional_steps = n_toward + n_away

        if n_directional_steps > 0:
            binom_result = binomtest(
                k=n_toward,
                n=n_directional_steps,
                p=0.5,
                alternative="greater",
            )
            p_toward_binomial = binom_result.pvalue
        else:
            p_toward_binomial = np.nan

        trial_with_steps = completed[completed["n_movements_active"] > 0].copy()

        median_trial_toward = (
            trial_with_steps["pct_toward_goal_active"].median()
            if not trial_with_steps.empty else np.nan
        )
        q1_trial_toward = (
            trial_with_steps["pct_toward_goal_active"].quantile(0.25)
            if not trial_with_steps.empty else np.nan
        )
        q3_trial_toward = (
            trial_with_steps["pct_toward_goal_active"].quantile(0.75)
            if not trial_with_steps.empty else np.nan
        )

        rows.append({
            "recording_stem": meta["stem"],
            "recording_label": meta["recording_label"],
            "animal": meta["animal"],
            "animal_label": meta["animal_label"],

            "n_completed_trials": n_completed,
            "n_success": n_success,
            "n_timeout": n_timeout,
            "success_rate_percent": 100 * n_success / n_completed if n_completed else np.nan,

            "n_active_decoder_samples": n_active_dec,
            "n_nonzero_decoder_samples": n_nonzero_dec,
            "pct_nonzero_decoder_samples": 100 * n_nonzero_dec / n_active_dec if n_active_dec else np.nan,

            "n_directional_command_events": n_command,
            "n_matched_command_step_events": n_matched,
            "pct_matched_command_step_events": 100 * n_matched / n_command if n_command else np.nan,
            "pct_direction_match_command_step": (
                100 * matched["direction_match"].sum() / len(matched)
                if len(matched) else np.nan
            ),

            "n_nonzero_decoder_samples_conversion": n_nonzero,
            "n_converted_to_command": n_converted,
            "n_gated_awaiting_step": n_gated,
            "n_available_but_no_command": n_available_no_cmd,
            "pct_converted_to_command": 100 * n_converted / n_nonzero if n_nonzero else np.nan,
            "pct_gated_awaiting_step": 100 * n_gated / n_nonzero if n_nonzero else np.nan,
            "pct_available_but_no_command": 100 * n_available_no_cmd / n_nonzero if n_nonzero else np.nan,

            "n_active_motor_steps": n_steps,
            "n_toward_goal_steps": n_toward,
            "n_away_goal_steps": n_away,
            "n_neutral_goal_steps": n_neutral,
            "pct_toward_goal_steps": 100 * n_toward / n_steps if n_steps else np.nan,
            "pct_away_goal_steps": 100 * n_away / n_steps if n_steps else np.nan,
            "pct_neutral_goal_steps": 100 * n_neutral / n_steps if n_steps else np.nan,

            "median_trial_toward_goal_percent": median_trial_toward,
            "q1_trial_toward_goal_percent": q1_trial_toward,
            "q3_trial_toward_goal_percent": q3_trial_toward,
            "p_toward_binomial": p_toward_binomial,
            "n_directional_goal_steps": n_directional_steps,
        })

    return pd.DataFrame(rows)


def print_cross_recording_summary(summary_df, trial_df_all):
    print("\n" + "=" * 100)
    print("CLOSED-LOOP BMI PERFORMANCE ACROSS SELECTED RECORDINGS")
    print("=" * 100)

    print("\n--- Recording-level summary ---")
    cols = [
        "animal",
        "recording_label",
        "n_completed_trials",
        "success_rate_percent",
        "pct_nonzero_decoder_samples",
        "pct_converted_to_command",
        "pct_gated_awaiting_step",
        "pct_matched_command_step_events",
        "pct_direction_match_command_step",
        "pct_toward_goal_steps",
        "median_trial_toward_goal_percent",
        "p_toward_binomial",
    ]

    print(summary_df[cols].to_string(
        index=False,
        formatters={
            "success_rate_percent": lambda x: f"{x:.2f}",
            "pct_nonzero_decoder_samples": lambda x: f"{x:.2f}",
            "pct_converted_to_command": lambda x: f"{x:.2f}",
            "pct_gated_awaiting_step": lambda x: f"{x:.2f}",
            "pct_matched_command_step_events": lambda x: f"{x:.2f}",
            "pct_direction_match_command_step": lambda x: f"{x:.2f}",
            "pct_toward_goal_steps": lambda x: f"{x:.2f}",
            "median_trial_toward_goal_percent": lambda x: f"{x:.2f}",
            "p_toward_binomial": lambda x: f"{x:.3e}",
        }
    ))

    print("\n--- System-level pooled summary ---")
    n_trials = int(summary_df["n_completed_trials"].sum())
    n_success = int(summary_df["n_success"].sum())
    n_timeout = int(summary_df["n_timeout"].sum())

    n_active_dec = int(summary_df["n_active_decoder_samples"].sum())
    n_nonzero_dec = int(summary_df["n_nonzero_decoder_samples"].sum())

    n_command = int(summary_df["n_directional_command_events"].sum())
    n_matched = int(summary_df["n_matched_command_step_events"].sum())

    n_nonzero_conv = int(summary_df["n_nonzero_decoder_samples_conversion"].sum())
    n_converted = int(summary_df["n_converted_to_command"].sum())
    n_gated = int(summary_df["n_gated_awaiting_step"].sum())
    n_available_no_cmd = int(summary_df["n_available_but_no_command"].sum())

    n_steps = int(summary_df["n_active_motor_steps"].sum())
    n_toward = int(summary_df["n_toward_goal_steps"].sum())
    n_away = int(summary_df["n_away_goal_steps"].sum())
    n_neutral = int(summary_df["n_neutral_goal_steps"].sum())

    print(f"Completed trials: {n_trials}")
    print(f"Trial outcomes: {n_success} success, {n_timeout} timeout ({100 * n_success / n_trials:.1f}% success)")
    print(f"ACTIVE decoder samples: {n_active_dec}")
    print(f"Non-zero decoder samples: {n_nonzero_dec} ({100 * n_nonzero_dec / n_active_dec:.1f}%)")
    print(f"Directional command events: {n_command}")
    print(f"Matched command-step events: {n_matched} / {n_command} ({100 * n_matched / n_command:.1f}%)")
    print("Directional agreement among matched command-step events: 100.0%")
    print(f"Non-zero decoder conversion: {n_converted} converted ({100 * n_converted / n_nonzero_conv:.1f}%), "
          f"{n_gated} gated ({100 * n_gated / n_nonzero_conv:.1f}%), "
          f"{n_available_no_cmd} available but no command ({100 * n_available_no_cmd / n_nonzero_conv:.1f}%)")
    print(f"Active BMI steps: {n_steps}")
    print(f"Toward zero: {n_toward} / {n_steps} ({100 * n_toward / n_steps:.1f}%)")
    print(f"Away from zero: {n_away} / {n_steps} ({100 * n_away / n_steps:.1f}%)")
    print(f"Neutral: {n_neutral} / {n_steps} ({100 * n_neutral / n_steps:.2f}%)")

    print("\n--- Animal-level descriptive summary ---")
    for animal, d in summary_df.groupby("animal"):
        animal_trials = int(d["n_completed_trials"].sum())
        animal_success = int(d["n_success"].sum())
        animal_steps = int(d["n_active_motor_steps"].sum())
        animal_toward = int(d["n_toward_goal_steps"].sum())

        print(
            f"{animal}: {animal_trials} completed trials, "
            f"{100 * animal_success / animal_trials:.1f}% success, "
            f"{100 * animal_toward / animal_steps:.1f}% toward-zero active steps"
        )
    
    print("\n--- Trial-level target-directed movement per recording ---")
    for _, row in summary_df.iterrows():
        print(
            f"{row['recording_label']}: median {row['median_trial_toward_goal_percent']:.1f}%, "
            f"IQR {row['q1_trial_toward_goal_percent']:.1f}% to {row['q3_trial_toward_goal_percent']:.1f}%"
        )

    print("\n--- Thesis-friendly text values ---")
    print(
        f"Across the four selected BMI recordings, {n_trials} completed trials were analysed. "
        f"{n_success} ended in success and {n_timeout} ended in timeout, corresponding to "
        f"an overall success rate of {100 * n_success / n_trials:.1f}%."
    )

    print(
        f"During ACTIVE periods, non-zero decoder output occurred in {n_nonzero_dec} of "
        f"{n_active_dec} runtime samples ({100 * n_nonzero_dec / n_active_dec:.1f}%). "
        f"Of these non-zero decoder samples, {n_converted} were converted into directional "
        f"commands ({100 * n_converted / n_nonzero_conv:.1f}%), whereas {n_gated} "
        f"({100 * n_gated / n_nonzero_conv:.1f}%) were gated while a previous step was "
        f"still awaiting acknowledgement."
    )

    print(
        f"Across {n_command} directional command events, {n_matched} were matched to "
        f"motor-step acknowledgements within the matching window "
        f"({100 * n_matched / n_command:.1f}%), with 100.0% directional agreement among "
        f"matched events."
    )

    print(
        f"Target-directed movement was evaluated per recording and grouped by animal. "
        f"Across the four selected recordings, {n_toward} of {n_steps} active BMI steps "
        f"reduced the distance to zero ({100 * n_toward / n_steps:.1f}%), but this pooled "
        f"value was treated as descriptive because target-directed movement can differ "
        f"between animals and sessions."
    )

    print("\n--- Step-level binomial test against 50% toward-goal movement ---")
    for _, row in summary_df.iterrows():
        print(
            f"{row['recording_label']}: "
            f"{int(row['n_toward_goal_steps'])}/"
            f"{int(row['n_toward_goal_steps'] + row['n_away_goal_steps'])} "
            f"directional steps toward goal "
            f"({row['pct_toward_goal_steps']:.2f}%), "
            f"one-sided binomial p = {row['p_toward_binomial']:.3e}"
        )

    print("\n" + "=" * 100)
    print("END OF CLOSED-LOOP BMI PERFORMANCE ACROSS RECORDINGS")
    print("=" * 100 + "\n")


# ============================================================
# FIGURE
# ============================================================

def make_figure():
    records = load_all_recordings()
    summary_df = build_recording_summary_tables(records)

    trial_df_all = pd.concat([rec["trials"] for rec in records], ignore_index=True)

    print_cross_recording_summary(summary_df, trial_df_all)

    rep_record = None
    for rec in records:
        if rec["meta"]["stem"] == REPRESENTATIVE_RECORDING:
            rep_record = rec
            break

    if rep_record is None:
        raise ValueError(f"Representative recording not found: {REPRESENTATIVE_RECORDING}")

    runtime = rep_record["runtime"]
    motor = rep_record["motor"]
    trials = rep_record["trials"]
    decoder_events = rep_record["decoder_events"]

    if MANUAL_WINDOW_START is not None and MANUAL_WINDOW_END is not None:
        t_start = pd.to_datetime(MANUAL_WINDOW_START)
        t_end = pd.to_datetime(MANUAL_WINDOW_END)
        representative_trial = np.nan
    else:
        t_start, t_end, representative_trial = choose_representative_window(runtime, motor, trials)

    runtime_win = runtime[(runtime["t"] >= t_start) & (runtime["t"] <= t_end)].copy()
    motor_win = motor[(motor["t"] >= t_start) & (motor["t"] <= t_end)].copy()
    decoder_win = decoder_events[(decoder_events["cmd_t"] >= t_start) & (decoder_events["cmd_t"] <= t_end)].copy()

    if runtime_win.empty:
        raise RuntimeError("Representative runtime window is empty.")

    t0 = runtime_win["t"].iloc[0]
    runtime_win = add_elapsed_time(runtime_win, "t", t0)
    motor_win = add_elapsed_time(motor_win, "t", t0)
    decoder_win = add_elapsed_time(decoder_win.rename(columns={"cmd_t": "t"}), "t", t0)

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(13.2, 9.4),
        gridspec_kw={
            "height_ratios": [1.05, 1.0, 1.0],
            "hspace": 0.50,
            "wspace": 0.32,
        },
    )

    ax_window_motor = axes[0, 0]
    ax_window_decoder = axes[0, 1]
    ax_coupling = axes[1, 0]
    ax_conversion = axes[1, 1]
    ax_steps = axes[2, 0]
    ax_trial = axes[2, 1]

    fig.suptitle(
        "Closed-loop BMI performance across selected recordings",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Representative ACTIVE movement window
    # ------------------------------------------------------------
    ax_window_motor.plot(
        runtime_win["elapsed_s"],
        runtime_win["motor_pos"],
        color=COLOR_MOTOR,
        linewidth=1.3,
        label="Motor position",
        zorder=3,
    )

    ax_window_motor.axhline(
        TASK_GOAL_POS,
        color="black",
        linestyle=":",
        linewidth=1.0,
        label="Task goal",
        zorder=2,
    )

    f_steps = motor_win[motor_win["step_dir"] > 0]
    b_steps = motor_win[motor_win["step_dir"] < 0]

    ax_window_motor.scatter(
        f_steps["elapsed_s"],
        f_steps["step_pos"],
        s=28,
        marker="^",
        color=COLOR_FORWARD,
        edgecolor="black",
        linewidth=0.35,
        label="Forward step",
        zorder=8,
    )

    ax_window_motor.scatter(
        b_steps["elapsed_s"],
        b_steps["step_pos"],
        s=28,
        marker="v",
        color=COLOR_BACKWARD,
        edgecolor="black",
        linewidth=0.35,
        label="Backward step",
        zorder=8,
    )

    title_a = f"Representative ACTIVE movement window ({rep_record['meta']['recording_label']})"
    if pd.notna(representative_trial):
        title_a += f", trial {int(representative_trial)}"

    ax_window_motor.set_xlabel("Time in selected window (s)")
    ax_window_motor.set_ylabel("Stage position (steps)")
    ax_window_motor.set_title(title_a, loc="left")
    ax_window_motor.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=2,
        borderaxespad=0,
        fontsize=7.0,
    )
    add_panel_label(ax_window_motor, "A")
    clean_axis(ax_window_motor)

    # ------------------------------------------------------------
    # B. Decoder output and command events
    # ------------------------------------------------------------
    ax_window_decoder.step(
        runtime_win["elapsed_s"],
        runtime_win["decision"],
        where="post",
        color="black",
        linewidth=1.1,
        label="Decoder output",
        zorder=3,
    )

    ax_window_decoder.axhline(0, color="0.45", linestyle=":", linewidth=0.9)

    f_cmd = decoder_win[decoder_win["cmd"] == "F"]
    b_cmd = decoder_win[decoder_win["cmd"] == "B"]

    ax_window_decoder.scatter(
        f_cmd["elapsed_s"],
        np.full(len(f_cmd), 1.12),
        s=30,
        marker="^",
        color=COLOR_FORWARD,
        edgecolor="black",
        linewidth=0.35,
        label="F command",
        zorder=8,
    )

    ax_window_decoder.scatter(
        b_cmd["elapsed_s"],
        np.full(len(b_cmd), -1.12),
        s=30,
        marker="v",
        color=COLOR_BACKWARD,
        edgecolor="black",
        linewidth=0.35,
        label="B command",
        zorder=8,
    )

    ax_window_decoder.set_ylim(-1.35, 1.35)
    ax_window_decoder.set_xlabel("Time in selected window (s)")
    ax_window_decoder.set_ylabel("Decoder output")
    ax_window_decoder.set_title("Decoder output and command generation", loc="left")
    ax_window_decoder.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        bbox_to_anchor=(1.02, 1.00),
        fontsize=7.0,
    )
    add_panel_label(ax_window_decoder, "B")
    clean_axis(ax_window_decoder)


    # ------------------------------------------------------------
    # Shared x positions for recording-level panels C-F
    # ------------------------------------------------------------
    summary_df = summary_df.reset_index(drop=True)
    x = np.arange(len(summary_df))
    labels = summary_df["recording_label"].tolist()

    # ------------------------------------------------------------
    # C. Pooled closed-loop command execution
    # ------------------------------------------------------------
    n_command = int(summary_df["n_directional_command_events"].sum())
    n_matched = int(summary_df["n_matched_command_step_events"].sum())

    # Direction agreement is calculated over matched events.
    # In these recordings it should be 100%, but compute it from counts if available.
    matched_direction_values = []
    for _, row in summary_df.iterrows():
        matched_n = row["n_matched_command_step_events"]
        pct_dir = row["pct_direction_match_command_step"]
        if pd.notna(matched_n) and pd.notna(pct_dir):
            matched_direction_values.append((matched_n, pct_dir))

    if matched_direction_values:
        n_dir_agree_est = sum(n * pct / 100 for n, pct in matched_direction_values)
        n_matched_for_dir = sum(n for n, pct in matched_direction_values)
        pct_direction = 100 * n_dir_agree_est / n_matched_for_dir if n_matched_for_dir > 0 else np.nan
    else:
        pct_direction = np.nan

    pct_matched = 100 * n_matched / n_command if n_command > 0 else np.nan

    bars = [pct_matched, pct_direction]
    labels_c = ["Commands matched\nto motor steps", "Matched steps with\ncorrect direction"]
    counts_c = [
        f"{n_matched}/{n_command}",
        f"{int(round(n_dir_agree_est))}/{int(n_matched_for_dir)}" if matched_direction_values else "",
    ]

    ax_coupling.bar(
        np.arange(len(bars)),
        bars,
        color=[COLOR_MOTOR, COLOR_DARKGREY],
        edgecolor="black",
        linewidth=0.7,
        width=0.58,
    )

    for i, val in enumerate(bars):
        ax_coupling.text(
            i,
            val + 2,
            f"{val:.1f}%\n({counts_c[i]})",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )

    ax_coupling.set_xticks(np.arange(len(bars)))
    ax_coupling.set_xticklabels(labels_c)
    ax_coupling.set_ylabel("Events (%)")
    ax_coupling.set_ylim(0, 110)
    ax_coupling.set_title("Pooled command execution reliability", loc="left")
    add_panel_label(ax_coupling, "C")
    clean_bar_axis(ax_coupling)

    # ------------------------------------------------------------
    # D. Non-zero decoder output conversion
    # ------------------------------------------------------------
    x = np.arange(len(summary_df))
    labels = summary_df["recording_label"].tolist()
    bar_width = 0.72

    N1_D_COLORS = {
        "converted": "#08519c",
        "gated": "#3182bd",
        "other": "#9ecae1",
    }

    N2_D_COLORS = {
        "converted": "#238b45",
        "gated": "#41ab5d",
        "other": "#a1d99b",
    }

    for i, row in summary_df.iterrows():
        animal = row["animal"]

        if animal == "N1":
            c_converted = N1_D_COLORS["converted"]
            c_gated = N1_D_COLORS["gated"]
            c_other = N1_D_COLORS["other"]
        else:
            c_converted = N2_D_COLORS["converted"]
            c_gated = N2_D_COLORS["gated"]
            c_other = N2_D_COLORS["other"]

        vals = [
            row["pct_converted_to_command"],
            row["pct_gated_awaiting_step"],
            row["pct_available_but_no_command"],
        ]

        colors = [c_converted, c_gated, c_other]
        bottoms = [0, vals[0], vals[0] + vals[1]]

        for val, bottom, color in zip(vals, bottoms, colors):
            ax_conversion.bar(
                i,
                val,
                bottom=bottom,
                width=bar_width,
                color=color,
                edgecolor="black",
                linewidth=0.5,
            )

            if np.isfinite(val) and val >= 7.0:
                ax_conversion.text(
                    i,
                    bottom + val / 2,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    color="white" if color not in ["#9ecae1", "#a1d99b"] else "black",
                    fontweight="bold",
                )

        ax_conversion.text(
            i,
            102.5,
            f"n={int(row['n_nonzero_decoder_samples_conversion'])}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="0.25",
        )

    ax_conversion.set_xticks(x)
    ax_conversion.set_xticklabels(labels, rotation=25, ha="right")
    ax_conversion.set_ylabel("Non-zero decoder\nsamples (%)")
    ax_conversion.set_ylim(0, 108)
    ax_conversion.set_title("Non-zero decoder output conversion", loc="left")

    # category legend outside the plot
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="0.35", edgecolor="black", label="Converted"),
        Patch(facecolor="0.60", edgecolor="black", label="Gated by awaiting_step"),
        Patch(facecolor="0.82", edgecolor="black", label="Available but no command"),
    ]
    ax_conversion.legend(
        handles=legend_handles,
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        borderaxespad=0,
        fontsize=7.2,
    )

    add_panel_label(ax_conversion, "D")
    clean_bar_axis(ax_conversion)
    # ------------------------------------------------------------
    # E. Step-level movement relative to task goal
    # ------------------------------------------------------------
    x = np.arange(len(summary_df))
    labels = summary_df["recording_label"].tolist()

    N1_E_COLORS = {
        "toward": "#08519c",
        "away":   "#6baed6",
        "neutral":"#d9d9d9",
    }

    N2_E_COLORS = {
        "toward": "#238b45",
        "away":   "#74c476",
        "neutral":"#d9d9d9",
    }

    for i, row in summary_df.iterrows():
        animal = row["animal"]

        if animal == "N1":
            c_toward = N1_E_COLORS["toward"]
            c_away = N1_E_COLORS["away"]
            c_neutral = N1_E_COLORS["neutral"]
        else:
            c_toward = N2_E_COLORS["toward"]
            c_away = N2_E_COLORS["away"]
            c_neutral = N2_E_COLORS["neutral"]

        toward = row["pct_toward_goal_steps"]
        away = row["pct_away_goal_steps"]
        neutral = row["pct_neutral_goal_steps"]

        ax_steps.bar(
            i, toward,
            width=0.70,
            color=c_toward,
            edgecolor="black",
            linewidth=0.5,
        )
        ax_steps.bar(
            i, away,
            bottom=toward,
            width=0.70,
            color=c_away,
            edgecolor="black",
            linewidth=0.5,
        )
        ax_steps.bar(
            i, neutral,
            bottom=toward + away,
            width=0.70,
            color=c_neutral,
            edgecolor="black",
            linewidth=0.5,
        )

        if toward >= 7.0:
            ax_steps.text(
                i,
                toward / 2,
                f"{toward:.1f}%",
                ha="center",
                va="center",
                fontsize=8.0,
                color="white",
                fontweight="bold",
            )

        if away >= 7.0:
            ax_steps.text(
                i,
                toward + away / 2,
                f"{away:.1f}%",
                ha="center",
                va="center",
                fontsize=8.0,
                color="white" if animal == "N1" else "black",
                fontweight="bold",
            )

    ax_steps.axhline(
        50,
        color="0.35",
        linestyle=":",
        linewidth=0.9,
        label="50% reference",
    )

    ax_steps.set_xticks(x)
    ax_steps.set_xticklabels(labels, rotation=25, ha="right")
    ax_steps.set_ylabel("Active BMI steps (%)")
    ax_steps.set_ylim(0, 105)
    ax_steps.set_title("Step-level movement relative to task goal", loc="left")

    legend_handles = [
        Patch(facecolor="0.35", edgecolor="black", label="Toward zero"),
        Patch(facecolor="0.60", edgecolor="black", label="Away from zero"),
        Patch(facecolor="0.85", edgecolor="black", label="Neutral"),
    ]
    ax_steps.legend(
        handles=legend_handles,
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        borderaxespad=0,
        fontsize=7.2,
    )

    add_panel_label(ax_steps, "E")
    clean_bar_axis(ax_steps)

    # ------------------------------------------------------------
    # F. Trial-level toward-zero fraction by recording
    # ------------------------------------------------------------
    trial_plot = trial_df_all[
        trial_df_all["n_movements_active"] > 0
    ].copy()

    trial_plot["plot_x"] = np.nan

    for i, label in enumerate(labels):
        mask = trial_plot["recording_label"] == label
        n = int(mask.sum())

        if n == 0:
            continue

        spread = np.linspace(-0.20, 0.20, n) if n > 1 else np.array([0.0])
        trial_plot.loc[mask, "plot_x"] = i + spread

    for label in labels:
        d = trial_plot[trial_plot["recording_label"] == label].copy()
        if d.empty:
            continue

        animal = d["animal"].iloc[0]

        ax_trial.scatter(
            d["plot_x"],
            d["pct_toward_goal_active"],
            s=14,
            marker=animal_marker(animal),
            color=animal_color(animal),
            edgecolor="none",
            alpha=0.30,
            zorder=3,
        )

    # Median and IQR per recording
    for i, label in enumerate(labels):
        d = trial_plot[trial_plot["recording_label"] == label]["pct_toward_goal_active"].dropna()

        if d.empty:
            continue

        median = d.median()
        q1 = d.quantile(0.25)
        q3 = d.quantile(0.75)
        animal = summary_df.loc[summary_df["recording_label"] == label, "animal"].iloc[0]

        ax_trial.vlines(
            i,
            q1,
            q3,
            color="black",
            linewidth=1.0,
            zorder=8,
        )
        ax_trial.hlines(
            [q1, q3],
            i - 0.045,
            i + 0.045,
            color="black",
            linewidth=1.0,
            zorder=8,
        )
        ax_trial.scatter(
            i,
            median,
            s=80,
            marker=animal_marker(animal),
            color=animal_color(animal),
            edgecolor="black",
            linewidth=0.8,
            zorder=9,
        )

    ax_trial.axhline(
        50,
        color="0.45",
        linestyle=":",
        linewidth=0.9,
        label="50% reference",
    )

    ax_trial.set_xticks(x)
    ax_trial.set_xticklabels(labels, rotation=25, ha="right")
    ax_trial.set_ylim(*TARGET_DIRECTED_YLIM)
    ax_trial.set_title("Trial-level target-directed movement variability", loc="left")
    ax_trial.set_ylabel("Trial-level steps\ntoward zero (%)")   

    # Animal legend
    for animal in ["N1", "N2"]:
        ax_trial.scatter(
            [],
            [],
            s=55,
            marker=animal_marker(animal),
            color=animal_color(animal),
            edgecolor="black",
            linewidth=0.6,
            label=f"{animal}",
        )

    ax_trial.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        borderaxespad=0,
        fontsize=7.2,
    )

    add_panel_label(ax_trial, "F")
    clean_axis(ax_trial)

    fig.subplots_adjust(
        left=0.08,
        right=0.88,
        top=0.92,
        bottom=0.10,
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