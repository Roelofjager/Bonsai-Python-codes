"""
Figure: Behavioural learning across rotary encoder sessions.

This script creates a multi-panel figure from the behavioural analysis tables.

The figure shows:
A. Success rate across sessions.
B. Active trial duration across sessions.
C. Success rate per starting position, early vs late.
D. Fraction of target-directed active encoder steps across sessions.
E. Path efficiency, early vs late.
F. Compact numerical summary.

Important:
- Incomplete trials without an end_reason are excluded from outcome-based analyses.
- Path-efficiency values outside 0 to 1 are treated as invalid for plotting and summaries.
  This avoids inflated path-efficiency values caused by under-counted active steps.

Input tables:
- behaviour_sessions.csv
- behaviour_trials.csv
- behaviour_steps.csv

Output:
- PNG and PDF figure
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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
        "RE_BEHAVIOUR_FIGURE_OUTPUT_DIR",
        TABLE_DIR / "figures"
    )
)

FIGURE_BASENAME = os.getenv(
    "RE_BEHAVIOUR_FIGURE_BASENAME",
    "figure_behaviour_learning_across_sessions"
)

SAVE_DPI = 700

# Minimum number of trials required to show a success-rate point
# for a starting position.
MIN_TRIALS_PER_START_POSITION = 2

# Plot limits.
PATH_EFFICIENCY_YLIM = (0, 1.05)
ACTIVE_DURATION_YLIM = (0, 50)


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

ANIMAL_MARKERS = {
    "N1": "o",
    "N2": "s",
}

ANIMAL_COLORS = {
    "N1": "#08519c",
    "N2": "#238b45",
}

COLOR_EARLY = "#bdbdbd"   # neutral grey for early
COLOR_LATE = "#08519c"    # dark blue for late

PERIOD_MARKERS = {
    "early": "o",
    "late": "^",
}

PERIOD_LABELS = {
    "early": "Early",
    "late": "Late",
}

# ============================================================
# HELPERS
# ============================================================

def load_tables():
    sessions = pd.read_csv(TABLE_DIR / "behaviour_sessions.csv")
    trials = pd.read_csv(TABLE_DIR / "behaviour_trials.csv")
    steps = pd.read_csv(TABLE_DIR / "behaviour_steps.csv")

    for df in [sessions, trials, steps]:
        if "recording_date" in df.columns:
            df["recording_date"] = pd.to_datetime(df["recording_date"], errors="coerce")

    # Convert trial booleans.
    for col in ["success", "timeout", "reached_target_ever"]:
        if col in trials.columns:
            trials[col] = trials[col].astype(str).str.lower().isin(["true", "1", "yes"])

    # Convert step booleans.
    for col in ["toward_target", "away_from_target", "neutral_to_target", "valid_discrete_step"]:
        if col in steps.columns:
            steps[col] = steps[col].astype(str).str.lower().isin(["true", "1", "yes"])

    # ------------------------------------------------------------
    # Important correction 1:
    # Exclude incomplete trials without a logged end reason.
    # These are likely final trials that were still ongoing when the recording ended.
    # ------------------------------------------------------------
    if "end_reason" in trials.columns:
        trials["end_reason"] = trials["end_reason"].fillna("").astype(str)
        trials = trials[trials["end_reason"] != ""].copy()

    # ------------------------------------------------------------
    # Important correction 2:
    # Create a conservative path-efficiency variable.
    # Values above 1 indicate that the number of active steps was probably
    # under-counted for that trial. These values are excluded from plotting
    # and summary statistics.
    # ------------------------------------------------------------
    trials["path_efficiency_valid"] = pd.to_numeric(
        trials["path_efficiency"],
        errors="coerce",
    )

    trials.loc[
        (trials["path_efficiency_valid"] < 0) |
        (trials["path_efficiency_valid"] > 1.0),
        "path_efficiency_valid"
    ] = np.nan

    # Numeric columns.
    numeric_trial_cols = [
        "trial_counter",
        "session_index_animal",
        "trial_index_animal",
        "start_position",
        "active_duration_s",
        "path_efficiency",
        "path_efficiency_valid",
        "frac_toward_target_steps",
    ]

    for col in numeric_trial_cols:
        if col in trials.columns:
            trials[col] = pd.to_numeric(trials[col], errors="coerce")

    numeric_step_cols = [
        "session_index_animal",
        "trial_counter",
        "step_pos",
        "step_dir",
        "distance_before",
        "distance_after",
        "delta_distance",
    ]

    for col in numeric_step_cols:
        if col in steps.columns:
            steps[col] = pd.to_numeric(steps[col], errors="coerce")

    return sessions, trials, steps


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="0.86", linewidth=0.45)
    ax.grid(True, axis="x", color="0.93", linewidth=0.35)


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


def session_success_table(trials):
    """
    Session-level success and duration table.

    Uses valid completed trials only, because incomplete trials were filtered
    in load_tables().

    The table includes:
    - success rate across all completed trials
    - median active duration across all completed trials
    - median active duration across successful trials only
    """
    rows = []

    for (animal, session_idx, file_name), d in trials.groupby(
        ["animal_id", "session_index_animal", "file_name"],
        dropna=False,
    ):
        d_success = d[d["success"] == True].copy()

        rows.append({
            "animal_id": animal,
            "session_index_animal": session_idx,
            "file_name": file_name,
            "n_trials": len(d),
            "n_success": int(d["success"].sum()),
            "n_timeout": int(d["timeout"].sum()) if "timeout" in d.columns else np.nan,
            "success_rate_percent": 100 * int(d["success"].sum()) / len(d) if len(d) else np.nan,
            "median_active_duration_s": d["active_duration_s"].median(),
            "mean_active_duration_s": d["active_duration_s"].mean(),
            "n_success_duration_trials": len(d_success),
            "median_success_active_duration_s": d_success["active_duration_s"].median() if len(d_success) else np.nan,
            "mean_success_active_duration_s": d_success["active_duration_s"].mean() if len(d_success) else np.nan,
        })

    return pd.DataFrame(rows)


def session_step_direction_table(steps):
    """
    Session-level fraction of active encoder steps that moved toward the target.
    """
    valid = steps[steps["valid_discrete_step"] == True].copy()

    if valid.empty:
        return pd.DataFrame(columns=[
            "animal_id",
            "session_index_animal",
            "file_name",
            "n_steps",
            "n_toward",
            "n_away",
            "toward_target_percent",
        ])

    tab = (
        valid
        .groupby(["animal_id", "session_index_animal", "file_name"], dropna=False)
        .agg(
            n_steps=("toward_target", "count"),
            n_toward=("toward_target", "sum"),
            n_away=("away_from_target", "sum"),
        )
        .reset_index()
    )

    tab["toward_target_percent"] = 100 * tab["n_toward"] / tab["n_steps"]

    return tab


def success_by_start_position(trials):
    """
    Early versus late success rate for each starting position.
    """
    df = trials.copy()
    df = df.dropna(subset=["start_position", "learning_period"])

    tab = (
        df
        .groupby(["animal_id", "learning_period", "start_position"], dropna=False)
        .agg(
            n_trials=("trial_counter", "count"),
            n_success=("success", "sum"),
        )
        .reset_index()
    )

    tab["success_rate_percent"] = 100 * tab["n_success"] / tab["n_trials"]

    tab = tab[tab["n_trials"] >= MIN_TRIALS_PER_START_POSITION].copy()

    return tab


def add_line_per_animal(ax, df, y_col, ylabel, title, ylim=None):
    animals = sorted(df["animal_id"].dropna().unique())

    for animal in animals:
        d = df[df["animal_id"] == animal].sort_values("session_index_animal")

        ax.plot(
            d["session_index_animal"],
            d[y_col],
            marker=animal_marker(animal),
            linestyle="-",
            linewidth=1.4,
            markersize=5.5,
            color=animal_color(animal),
            label=str(animal),
        )

    ax.set_xlabel("Session index")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title(title, loc="left")
    clean_axis(ax)


def format_pct(value):
    if pd.isna(value):
        return "nan"
    return f"{value:.1f}%"


def format_float(value, ndigits=3):
    if pd.isna(value):
        return "nan"
    return f"{value:.{ndigits}f}"


def print_summary(sessions, trials, steps):
    """
    Print detailed terminal summaries for the behavioural learning analysis.

    These summaries are intended to support the Results text and to help check
    whether the plotted trends are meaningful.
    """
    valid_steps = steps[steps["valid_discrete_step"] == True].copy()
    valid_path = trials["path_efficiency_valid"].dropna()

    print("\n" + "=" * 80)
    print("BEHAVIOURAL LEARNING ANALYSIS SUMMARY")
    print("=" * 80)

    # ------------------------------------------------------------
    # 1. Dataset overview
    # ------------------------------------------------------------
    print("\n--- Dataset overview ---")

    n_sessions = len(sessions)
    n_trials = len(trials)
    n_success = int(trials["success"].sum()) if n_trials else 0
    n_timeout = int(trials["timeout"].sum()) if n_trials else 0
    n_steps = len(valid_steps)
    n_toward = int(valid_steps["toward_target"].sum()) if n_steps else 0
    n_away = int(valid_steps["away_from_target"].sum()) if n_steps else 0

    print(f"Sessions included: {n_sessions}")
    print(f"Completed trials included: {n_trials}")
    print(
        f"Trial outcomes: {n_success} success, {n_timeout} timeout "
        f"({format_pct(100 * n_success / n_trials if n_trials else np.nan)} success)"
    )
    print(f"Valid active encoder steps: {n_steps}")
    print(
        f"Target-directed steps: {n_toward} toward, {n_away} away "
        f"({format_pct(100 * n_toward / n_steps if n_steps else np.nan)} toward)"
    )

    if len(valid_path) > 0:
        print(
            f"Path efficiency: median {format_float(valid_path.median())}, "
            f"mean {format_float(valid_path.mean())}, "
            f"IQR {format_float(valid_path.quantile(0.25))} to {format_float(valid_path.quantile(0.75))}"
        )
        print(f"Trials with valid path efficiency: {len(valid_path)} / {n_trials}")

    # ------------------------------------------------------------
    # 2. Per-animal summary
    # ------------------------------------------------------------
    print("\n--- Per-animal summary ---")

    animal_rows = []

    for animal, d in trials.groupby("animal_id"):
        d_steps = valid_steps[valid_steps["animal_id"] == animal].copy()

        n_animal_trials = len(d)
        n_animal_success = int(d["success"].sum())
        n_animal_timeout = int(d["timeout"].sum())

        n_animal_steps = len(d_steps)
        n_animal_toward = int(d_steps["toward_target"].sum()) if n_animal_steps else 0

        animal_rows.append({
            "animal_id": animal,
            "sessions": int(sessions[sessions["animal_id"] == animal]["file_name"].nunique()),
            "trials": n_animal_trials,
            "success": n_animal_success,
            "timeout": n_animal_timeout,
            "success_rate_%": 100 * n_animal_success / n_animal_trials if n_animal_trials else np.nan,
            "median_active_duration_s": d["active_duration_s"].median(),
            "active_encoder_steps": n_animal_steps,
            "toward_steps_%": 100 * n_animal_toward / n_animal_steps if n_animal_steps else np.nan,
            "median_path_efficiency": d["path_efficiency_valid"].median(),
        })

    animal_summary = pd.DataFrame(animal_rows)

    if not animal_summary.empty:
        print(animal_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ------------------------------------------------------------
    # 3. Early vs late summary
    # ------------------------------------------------------------
    print("\n--- Early versus late learning summary ---")

    period_rows = []

    for (animal, period), d in trials.groupby(["animal_id", "learning_period"]):
        d_steps = valid_steps[
            (valid_steps["animal_id"] == animal) &
            (valid_steps["learning_period"] == period)
        ].copy()

        n_period_trials = len(d)
        n_period_success = int(d["success"].sum())
        n_period_timeout = int(d["timeout"].sum())

        n_period_steps = len(d_steps)
        n_period_toward = int(d_steps["toward_target"].sum()) if n_period_steps else 0
        n_period_away = int(d_steps["away_from_target"].sum()) if n_period_steps else 0

        period_rows.append({
            "animal_id": animal,
            "learning_period": period,
            "trials": n_period_trials,
            "success": n_period_success,
            "timeout": n_period_timeout,
            "success_rate_%": 100 * n_period_success / n_period_trials if n_period_trials else np.nan,
            "median_active_duration_s": d["active_duration_s"].median(),
            "mean_active_duration_s": d["active_duration_s"].mean(),
            "active_encoder_steps": n_period_steps,
            "toward_steps_%": 100 * n_period_toward / n_period_steps if n_period_steps else np.nan,
            "away_steps_%": 100 * n_period_away / n_period_steps if n_period_steps else np.nan,
            "median_path_efficiency": d["path_efficiency_valid"].median(),
            "mean_path_efficiency": d["path_efficiency_valid"].mean(),
            "median_success_active_duration_s": d[d["success"] == True]["active_duration_s"].median(),
        })

    period_summary = pd.DataFrame(period_rows)

    if not period_summary.empty:
        print(period_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ------------------------------------------------------------
    # 4. Session-level summary
    # ------------------------------------------------------------
    print("\n--- Session-level summary ---")

    session_perf = session_success_table(trials)
    session_steps = session_step_direction_table(steps)

    session_summary = session_perf.merge(
        session_steps[[
            "animal_id",
            "session_index_animal",
            "file_name",
            "n_steps",
            "toward_target_percent",
        ]],
        on=["animal_id", "session_index_animal", "file_name"],
        how="left",
    )

    session_summary = session_summary.sort_values(["animal_id", "session_index_animal"])

    if not session_summary.empty:
        print(
            session_summary[[
                "animal_id",
                "session_index_animal",
                "file_name",
                "n_trials",
                "success_rate_percent",
                "median_active_duration_s",
                "n_steps",
                "toward_target_percent",
            ]].to_string(index=False, float_format=lambda x: f"{x:.3f}")
        )

    # ------------------------------------------------------------
    # 5. Success rate per starting position
    # ------------------------------------------------------------
    print("\n--- Success rate per starting position, early versus late ---")

    start_summary = success_by_start_position(trials)

    if not start_summary.empty:
        start_summary = start_summary.sort_values(
            ["animal_id", "learning_period", "start_position"]
        )

        print(
            start_summary[[
                "animal_id",
                "learning_period",
                "start_position",
                "n_trials",
                "n_success",
                "success_rate_percent",
            ]].to_string(index=False, float_format=lambda x: f"{x:.3f}")
        )
    else:
        print("No start-position summary available.")

    # ------------------------------------------------------------
    # 6. Path-efficiency validity check
    # ------------------------------------------------------------
    print("\n--- Path-efficiency validity check ---")

    raw_path = pd.to_numeric(trials["path_efficiency"], errors="coerce")
    valid_path_mask = trials["path_efficiency_valid"].notna()

    n_raw_path = int(raw_path.notna().sum())
    n_valid_path = int(valid_path_mask.sum())
    n_invalid_path = int(n_raw_path - n_valid_path)
    n_above_one = int((raw_path > 1.0).sum())
    n_below_zero = int((raw_path < 0).sum())

    print(f"Trials with raw path efficiency: {n_raw_path}")
    print(f"Trials with valid path efficiency in [0, 1]: {n_valid_path}")
    print(f"Excluded path-efficiency values: {n_invalid_path}")
    print(f"Values above 1.0: {n_above_one}")
    print(f"Values below 0.0: {n_below_zero}")

    # ------------------------------------------------------------
    # 7. Main thesis-friendly summary statements
    # ------------------------------------------------------------
    print("\n--- Thesis-friendly summary statements ---")

    print(
        f"Across {n_sessions} behavioural sessions, {n_trials} completed trials were reconstructed. "
        f"{n_success} trials ended in success and {n_timeout} ended in timeout, "
        f"corresponding to an overall success rate of "
        f"{format_pct(100 * n_success / n_trials if n_trials else np.nan)}."
    )

    print(
        f"Across all active trial periods, {n_steps} valid encoder-driven motor steps were identified. "
        f"{n_toward} steps reduced the distance to the target and {n_away} increased it, "
        f"corresponding to {format_pct(100 * n_toward / n_steps if n_steps else np.nan)} "
        f"target-directed steps."
    )

    if not period_summary.empty:
        for animal in sorted(period_summary["animal_id"].dropna().unique()):
            d = period_summary[period_summary["animal_id"] == animal]

            early = d[d["learning_period"] == "early"]
            late = d[d["learning_period"] == "late"]

            if not early.empty and not late.empty:
                early_success = early["success_rate_%"].iloc[0]
                late_success = late["success_rate_%"].iloc[0]
                early_path = early["median_path_efficiency"].iloc[0]
                late_path = late["median_path_efficiency"].iloc[0]
                early_toward = early["toward_steps_%"].iloc[0]
                late_toward = late["toward_steps_%"].iloc[0]

                print(
                    f"For {animal}, success rate changed from "
                    f"{format_pct(early_success)} in early trials to {format_pct(late_success)} in late trials. "
                    f"Median path efficiency changed from {format_float(early_path)} to {format_float(late_path)}, "
                    f"and target-directed steps changed from {format_pct(early_toward)} to {format_pct(late_toward)}."
                )

    print("\n" + "=" * 80)
    print("END OF BEHAVIOURAL LEARNING SUMMARY")
    print("=" * 80 + "\n")

def save_learning_summary_tables(sessions, trials, steps):
    """
    Save the main summary tables used in the terminal output.
    """
    valid_steps = steps[steps["valid_discrete_step"] == True].copy()

    session_perf = session_success_table(trials)
    session_steps = session_step_direction_table(steps)
    start_summary = success_by_start_position(trials)

    session_summary = session_perf.merge(
        session_steps[[
            "animal_id",
            "session_index_animal",
            "file_name",
            "n_steps",
            "toward_target_percent",
        ]],
        on=["animal_id", "session_index_animal", "file_name"],
        how="left",
    )

    period_rows = []

    for (animal, period), d in trials.groupby(["animal_id", "learning_period"]):
        d_steps = valid_steps[
            (valid_steps["animal_id"] == animal) &
            (valid_steps["learning_period"] == period)
        ].copy()

        n_period_trials = len(d)
        n_period_success = int(d["success"].sum())
        n_period_timeout = int(d["timeout"].sum())

        n_period_steps = len(d_steps)
        n_period_toward = int(d_steps["toward_target"].sum()) if n_period_steps else 0
        n_period_away = int(d_steps["away_from_target"].sum()) if n_period_steps else 0

        period_rows.append({
            "animal_id": animal,
            "learning_period": period,
            "trials": n_period_trials,
            "success": n_period_success,
            "timeout": n_period_timeout,
            "success_rate_percent": 100 * n_period_success / n_period_trials if n_period_trials else np.nan,
            "median_active_duration_s": d["active_duration_s"].median(),
            "mean_active_duration_s": d["active_duration_s"].mean(),
            "active_encoder_steps": n_period_steps,
            "toward_steps_percent": 100 * n_period_toward / n_period_steps if n_period_steps else np.nan,
            "away_steps_percent": 100 * n_period_away / n_period_steps if n_period_steps else np.nan,
            "median_path_efficiency": d["path_efficiency_valid"].median(),
            "mean_path_efficiency": d["path_efficiency_valid"].mean(),
        })

    period_summary = pd.DataFrame(period_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    session_summary.to_csv(
        OUTPUT_DIR / f"{FIGURE_BASENAME}_session_summary.csv",
        index=False,
    )

    period_summary.to_csv(
        OUTPUT_DIR / f"{FIGURE_BASENAME}_early_late_summary.csv",
        index=False,
    )

    start_summary.to_csv(
        OUTPUT_DIR / f"{FIGURE_BASENAME}_start_position_summary.csv",
        index=False,
    )

    print(f"[SAVED] {OUTPUT_DIR / f'{FIGURE_BASENAME}_session_summary.csv'}")
    print(f"[SAVED] {OUTPUT_DIR / f'{FIGURE_BASENAME}_early_late_summary.csv'}")
    print(f"[SAVED] {OUTPUT_DIR / f'{FIGURE_BASENAME}_start_position_summary.csv'}")
# ============================================================
# FIGURE
# ============================================================

def make_figure():
    sessions, trials, steps = load_tables()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print_summary(sessions, trials, steps)
    save_learning_summary_tables(sessions, trials, steps)

    session_perf = session_success_table(trials)
    session_steps = session_step_direction_table(steps)
    start_success = success_by_start_position(trials)

    animals = sorted(trials["animal_id"].dropna().unique())

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(12.0, 9.2),
        gridspec_kw={
            "height_ratios": [1.0, 1.15, 1.05],
            "hspace": 0.52,
            "wspace": 0.30,
        },
    )

    ax_success = axes[0, 0]
    ax_duration = axes[0, 1]
    ax_start = axes[1, 0]
    ax_toward = axes[1, 1]
    ax_path = axes[2, 0]
    ax_empty = axes[2, 1]
    ax_empty.axis("off")

    fig.suptitle(
        "Behavioural learning during rotary encoder control",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Success rate across sessions
    # ------------------------------------------------------------
    add_line_per_animal(
        ax=ax_success,
        df=session_perf,
        y_col="success_rate_percent",
        ylabel="Success rate (%)",
        title="Success rate across sessions",
        ylim=(0, 105),
    )
    ax_success.legend(title="Animal", frameon=False)
    add_panel_label(ax_success, "A")

    # ------------------------------------------------------------
    # B. Active duration across sessions
    # ------------------------------------------------------------
    for animal in animals:
        d = session_perf[session_perf["animal_id"] == animal].sort_values("session_index_animal")

        # All completed trials
        ax_duration.plot(
            d["session_index_animal"],
            d["median_active_duration_s"],
            marker=animal_marker(animal),
            linestyle="-",
            linewidth=1.3,
            markersize=5.2,
            color=animal_color(animal),
            alpha=0.95,
            label=f"{animal} all trials",
        )

        # Successful trials only
        ax_duration.plot(
            d["session_index_animal"],
            d["median_success_active_duration_s"],
            marker=animal_marker(animal),
            linestyle="--",
            linewidth=1.3,
            markersize=5.2,
            color=animal_color(animal),
            alpha=0.95,
            label=f"{animal} success only",
        )

    ax_duration.axhline(
        45,
        color="0.45",
        linestyle=":",
        linewidth=0.9,
        label="Timeout limit",
    )

    ax_duration.set_xlabel("Session index")
    ax_duration.set_ylabel("Median active\nduration (s)")
    ax_duration.set_title("Active trial duration across sessions", loc="left")

    if ACTIVE_DURATION_YLIM is not None:
        ax_duration.set_ylim(*ACTIVE_DURATION_YLIM)

    ax_duration.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        fontsize=7.2,
        ncol=1,
        borderaxespad=0,
    )

    add_panel_label(ax_duration, "B")
    clean_axis(ax_duration)

    # ------------------------------------------------------------
    # C. Success rate per starting position, early vs late
    # ------------------------------------------------------------
    if not start_success.empty:
        for animal in animals:
            for period, shift in [
                ("early", -0.10),
                ("late", 0.10),
            ]:
                d = start_success[
                    (start_success["animal_id"] == animal) &
                    (start_success["learning_period"] == period)
                ].sort_values("start_position")

                if d.empty:
                    continue

                x = d["start_position"].astype(float) + shift

                ax_start.scatter(
                    x,
                    d["success_rate_percent"],
                    s=42,
                    marker=PERIOD_MARKERS.get(period, "o"),
                    facecolor=animal_color(animal),
                    edgecolor="black",
                    linewidth=0.45,
                    alpha=0.90 if period == "late" else 0.55,
                    label=f"{animal} {PERIOD_LABELS.get(period, period)}",
                    zorder=5,
                )

                ax_start.plot(
                    x,
                    d["success_rate_percent"],
                    color=animal_color(animal),
                    linestyle="-" if period == "late" else "--",
                    linewidth=1.0,
                    alpha=0.85 if period == "late" else 0.45,
                    zorder=4,
                )

    ax_start.axvline(0, color="0.45", linestyle=":", linewidth=0.9)
    ax_start.set_xlabel("Starting position (steps)")
    ax_start.set_ylabel("Success rate (%)")
    ax_start.set_ylim(0, 105)
    ax_start.set_title("Success rate per starting position", loc="left")
    ax_start.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        ncol=2,
        fontsize=7.2,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        borderaxespad=0,
        title="Early / late",
        title_fontsize=7.8,
    )

    add_panel_label(ax_start, "C")
    clean_axis(ax_start)

    # ------------------------------------------------------------
    # D. Target-directed movement across sessions
    # ------------------------------------------------------------
    if not session_steps.empty:
        add_line_per_animal(
            ax=ax_toward,
            df=session_steps,
            y_col="toward_target_percent",
            ylabel="Steps toward\ntarget (%)",
            title="Target-directed movement across sessions",
            ylim=(0, 105),
        )
        ax_toward.axhline(
            50,
            color="0.45",
            linestyle=":",
            linewidth=0.9,
            label="50% reference",
        )

        ax_toward.legend(
            title="Animal",
            frameon=True,
            facecolor="white",
            edgecolor="0.85",
            framealpha=0.92,
            loc="upper right",
            fontsize=7.5,
            title_fontsize=8,
        )
    else:
        ax_toward.text(
            0.5,
            0.5,
            "No valid active encoder steps",
            transform=ax_toward.transAxes,
            ha="center",
            va="center",
            color="0.35",
        )

    add_panel_label(ax_toward, "D")

    # ------------------------------------------------------------
    # E. Path efficiency, early vs late
    # ------------------------------------------------------------
    pe_trials = trials.dropna(subset=["path_efficiency_valid", "learning_period"]).copy()

    periods = ["early", "late"]
    base_x = np.arange(len(periods))

    for i, period in enumerate(periods):
        d_period = pe_trials[pe_trials["learning_period"] == period].copy()

        for animal in animals:
            d = d_period[d_period["animal_id"] == animal]["path_efficiency_valid"].dropna()

            if d.empty:
                continue

            x_center = i + (-0.10 if animal == "N1" else 0.10)

            # Trial-level points with mild horizontal spread.
            if len(d) > 1:
                spread = np.linspace(-0.035, 0.035, len(d))
            else:
                spread = np.array([0.0])

            x_vals = np.full(len(d), x_center) + spread

            ax_path.scatter(
                x_vals,
                d,
                s=10,
                alpha=0.25,
                marker=animal_marker(animal),
                color=animal_color(animal),
                edgecolor="none",
                zorder=3,
            )

            median = d.median()
            q1 = d.quantile(0.25)
            q3 = d.quantile(0.75)

            # IQR line
            ax_path.vlines(
                x_center,
                q1,
                q3,
                color="black",
                linewidth=1.0,
                zorder=8,
            )

            # Q1 and Q3 caps
            ax_path.hlines(
                [q1, q3],
                x_center - 0.045,
                x_center + 0.045,
                color="black",
                linewidth=1.0,
                zorder=8,
            )

            # Median marker
            ax_path.scatter(
                x_center,
                median,
                s=70,
                marker=animal_marker(animal),
                color=animal_color(animal),
                edgecolor="black",
                linewidth=0.8,
                zorder=9,
                label=f"{animal}" if i == 0 else None,
            )

    ax_path.set_xticks(base_x)
    ax_path.set_xticklabels(["Early", "Late"])
    ax_path.set_xlim(-0.45, 1.45)
    ax_path.set_ylabel("Path efficiency")
    ax_path.set_ylim(*PATH_EFFICIENCY_YLIM)
    ax_path.set_title("Path efficiency early vs late", loc="left")
    ax_path.legend(title="Animal", frameon=False)
    add_panel_label(ax_path, "E")
    clean_axis(ax_path)

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------
    fig.subplots_adjust(
        left=0.08,
        right=0.90,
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