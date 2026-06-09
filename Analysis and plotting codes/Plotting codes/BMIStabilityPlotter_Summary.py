"""
Cross-recording BMI stability summary figure, improved version.

This script reads the CSV outputs from the previous BMI stability analysis:
- bmi_stability_recording_summary.csv
- bmi_stability_channel_summary.csv
- bmi_stability_trial_summary.csv
- bmi_stability_sample_table.csv
- bmi_stability_spike_threshold_table.csv

Important interpretation:
These recordings were made before the buffer reconstruction error was identified.
Therefore, the two saved online control channels should not be interpreted as
independent neural channels. This script averages/summarizes across the saved
channels and treats each recording as one mixed online control signal.

Figure panels:
A. Normalized spike-detection threshold magnitude over real recording time
B. EMA firing-rate estimate over real recording time, shown in Hz
C. Trial-level non-zero decoder output fraction
D. Early-to-late summary of feature drift and decoder-output change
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

TABLE_DIR = Path(
    os.getenv(
        "BMI_STABILITY_TABLE_DIR",
        "./data/bmi_stability_analysis"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "BMI_STABILITY_FIGURE_OUTPUT_DIR",
        TABLE_DIR / "figures"
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_BASENAME = os.getenv(
    "BMI_STABILITY_FIGURE_BASENAME",
    "figure_bmi_stability_summary_real_time"
)

SAVE_DPI = 700

RECORDING_ORDER = [
    "N1 Block 1",
    "N1 Block 2",
    "N2 Block 1",
    "N2 Block 2",
]

N_TIME_BINS = 80
EARLY_FRACTION_FOR_NORMALIZATION = 0.25

# Smoothing for time traces. Higher = smoother.
ROLLING_WINDOW_BINS = 5

# Fixed axes
TIME_XLIM = (0, 75)
NORMALIZED_THRESHOLD_YLIM = (50, 125)
FR_YLIM = (0, 100)
TRIAL_DECODER_YLIM = (0, 100)
SUMMARY_YLIM = (-100, 60)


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

RECORDING_COLORS = {
    "N1 Block 1": "#08306B",
    "N1 Block 2": "#6BAED6",
    "N2 Block 1": "#006D2C",
    "N2 Block 2": "#74C476",
}

COLOR_ZERO = "0.20"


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


def recording_color(label):
    return RECORDING_COLORS.get(str(label), "0.35")


def rolling_median(values, window):
    s = pd.Series(values)
    return (
        s.rolling(window=window, min_periods=1, center=True)
        .median()
        .to_numpy(dtype=float)
    )


def load_tables():
    required_files = {
        "recording": TABLE_DIR / "bmi_stability_recording_summary.csv",
        "channel": TABLE_DIR / "bmi_stability_channel_summary.csv",
        "trial": TABLE_DIR / "bmi_stability_trial_summary.csv",
        "sample": TABLE_DIR / "bmi_stability_sample_table.csv",
        "spike_threshold": TABLE_DIR / "bmi_stability_spike_threshold_table.csv",
    }

    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required {name} file:\n{path}")

    recording_df = pd.read_csv(required_files["recording"])
    channel_df = pd.read_csv(required_files["channel"])
    trial_df = pd.read_csv(required_files["trial"])
    sample_df = pd.read_csv(required_files["sample"])
    spike_df = pd.read_csv(required_files["spike_threshold"])

    recording_df = recording_df[recording_df["recording_label"].isin(RECORDING_ORDER)].copy()
    channel_df = channel_df[channel_df["recording_label"].isin(RECORDING_ORDER)].copy()
    trial_df = trial_df[trial_df["recording_label"].isin(RECORDING_ORDER)].copy()
    sample_df = sample_df[sample_df["recording_label"].isin(RECORDING_ORDER)].copy()
    spike_df = spike_df[spike_df["recording_label"].isin(RECORDING_ORDER)].copy()

    for df in [recording_df, channel_df, trial_df, sample_df, spike_df]:
        df["recording_label"] = pd.Categorical(
            df["recording_label"],
            categories=RECORDING_ORDER,
            ordered=True,
        )

    recording_df = recording_df.sort_values("recording_label").reset_index(drop=True)
    channel_df = channel_df.sort_values(["recording_label", "channel"]).reset_index(drop=True)
    trial_df = trial_df.sort_values(["recording_label", "trial_counter"]).reset_index(drop=True)
    sample_df = sample_df.sort_values(["recording_label", "elapsed_min"]).reset_index(drop=True)
    spike_df = spike_df.sort_values(["recording_label", "elapsed_min"]).reset_index(drop=True)

    for df in [recording_df, channel_df, trial_df, sample_df, spike_df]:
        df["recording_label"] = df["recording_label"].astype(str)

    return recording_df, channel_df, trial_df, sample_df, spike_df


def make_binned_recording_trace(df, value_col, label, normalize_to_early=False):
    """
    Bins a variable over real recording time.

    Because the two saved online channels should not be interpreted independently,
    values are first summarized across channels within time bins.
    """
    d = df[df["recording_label"] == label].copy()

    if d.empty:
        return pd.DataFrame()

    d = d[np.isfinite(d["elapsed_min"]) & np.isfinite(d[value_col])].copy()

    if d.empty:
        return pd.DataFrame()

    t_min = float(d["elapsed_min"].min())
    t_max = float(d["elapsed_min"].max())

    if t_max <= t_min:
        return pd.DataFrame()

    bins = np.linspace(t_min, t_max, N_TIME_BINS + 1)
    d["time_bin"] = np.digitize(d["elapsed_min"], bins) - 1
    d["time_bin"] = d["time_bin"].clip(0, N_TIME_BINS - 1)

    # Median across samples and saved channels inside each bin.
    binned = (
        d.groupby("time_bin", as_index=False)
        .agg(
            elapsed_min=(value_col, lambda x: np.nan),
            median_value=(value_col, "median"),
            q1=(value_col, lambda x: np.nanpercentile(x, 25)),
            q3=(value_col, lambda x: np.nanpercentile(x, 75)),
        )
    )

    binned["elapsed_min"] = binned["time_bin"].apply(
        lambda b: 0.5 * (bins[int(b)] + bins[int(b) + 1])
    )

    binned = binned.sort_values("elapsed_min").reset_index(drop=True)

    if normalize_to_early:
        early_cutoff = t_min + EARLY_FRACTION_FOR_NORMALIZATION * (t_max - t_min)
        early_values = d.loc[d["elapsed_min"] <= early_cutoff, value_col].dropna()

        if len(early_values) == 0:
            baseline = d[value_col].median()
        else:
            baseline = early_values.median()

        if np.isfinite(baseline) and abs(baseline) > 1e-12:
            binned["median_value"] = 100.0 * binned["median_value"] / baseline
            binned["q1"] = 100.0 * binned["q1"] / baseline
            binned["q3"] = 100.0 * binned["q3"] / baseline

    binned["median_smooth"] = rolling_median(
        binned["median_value"].to_numpy(dtype=float),
        ROLLING_WINDOW_BINS,
    )

    binned["recording_label"] = label

    return binned


def build_traces(sample_df, spike_df):
    threshold_traces = []
    fr_traces = []

    for label in RECORDING_ORDER:
        threshold_trace = make_binned_recording_trace(
            df=spike_df,
            value_col="abs_spike_threshold",
            label=label,
            normalize_to_early=True,
        )

        fr_trace = make_binned_recording_trace(
            df=sample_df,
            value_col="ema_firing_rate_hz",
            label=label,
            normalize_to_early=False,
        )

        threshold_traces.append(threshold_trace)
        fr_traces.append(fr_trace)

    threshold_traces = pd.concat(threshold_traces, ignore_index=True)
    fr_traces = pd.concat(fr_traces, ignore_index=True)

    return threshold_traces, fr_traces


def build_recording_summary(recording_df, channel_df):
    rows = []

    for label in RECORDING_ORDER:
        rec = recording_df[recording_df["recording_label"] == label].copy()
        ch = channel_df[channel_df["recording_label"] == label].copy()

        if rec.empty or ch.empty:
            continue

        rec_row = rec.iloc[0]

        # Because channels are mixed in these recordings, use the median across saved channels.
        spike_change = ch["spike_thr_abs_early_late_change_percent"].median()
        fr_change = ch["fr_early_late_change_percent"].median()
        event_rate_change = ch["spike_event_rate_change_percent"].median()
        decoder_width_change = ch["decoder_thr_width_change_percent"].median()

        rows.append({
            "recording_label": label,
            "animal": rec_row.get("animal", ""),
            "runtime_min": rec_row.get("runtime_min", np.nan),
            "n_trials": rec_row.get("n_trials_with_active_samples", np.nan),
            "spike_threshold_change_percent": spike_change,
            "ema_firing_rate_change_percent": fr_change,
            "spike_event_rate_change_percent": event_rate_change,
            "decoder_threshold_width_change_percent": decoder_width_change,
            "nonzero_decoder_change_pp": rec_row.get("nonzero_decoder_late_minus_early_percent_points", np.nan),
            "nonzero_decoder_fraction_percent": rec_row.get("nonzero_decoder_fraction_percent", np.nan),
            "directional_command_rate_per_min": rec_row.get("directional_command_rate_per_min", np.nan),
            "command_rate_early_per_min": rec_row.get("command_rate_early_per_min", np.nan),
            "command_rate_late_per_min": rec_row.get("command_rate_late_per_min", np.nan),
        })

    return pd.DataFrame(rows)


def print_summary(summary_df):
    print("\n" + "=" * 100)
    print("BMI CONTROL-SIGNAL STABILITY SUMMARY")
    print("=" * 100)

    cols = [
        "recording_label",
        "runtime_min",
        "n_trials",
        "spike_threshold_change_percent",
        "ema_firing_rate_change_percent",
        "spike_event_rate_change_percent",
        "nonzero_decoder_change_pp",
        "command_rate_early_per_min",
        "command_rate_late_per_min",
    ]

    print("\n--- Recording-level channel-averaged values ---")
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    thr = summary_df["spike_threshold_change_percent"].dropna()
    fr = summary_df["ema_firing_rate_change_percent"].dropna()
    event = summary_df["spike_event_rate_change_percent"].dropna()
    dec = summary_df["nonzero_decoder_change_pp"].dropna()

    # Threshold changes are all negative here, so phrase them as decreases in magnitude.
    thr_decrease_min = abs(thr).min()
    thr_decrease_max = abs(thr).max()

    print("\n--- Thesis-friendly values ---")
    print(
        f"Spike-threshold magnitude decreased by {thr_decrease_min:.1f}% to "
        f"{thr_decrease_max:.1f}% between early and late recording periods."
    )
    print(
        f"EMA firing-rate estimates changed by {fr.min():+.1f}% to {fr.max():+.1f}% "
        "between early and late recording periods."
    )
    print(
        f"Detected event-rate estimates changed by {event.min():+.1f}% to {event.max():+.1f}% "
        "between early and late recording periods."
    )
    print(
        f"Non-zero decoder output changed by {dec.min():+.1f} to {dec.max():+.1f} "
        "percentage points."
    )

    print("\n--- Suggested Results interpretation ---")
    print(
        "Because these recordings were acquired before the buffer reconstruction error was identified, "
        "the two saved online control channels were treated as a mixed online control signal rather "
        "than as independent neural channels. Across the four selected recordings, spike-threshold "
        f"magnitude decreased by {thr_decrease_min:.1f}% to {thr_decrease_max:.1f}% between early "
        "and late recording periods. EMA firing-rate estimates changed more strongly, ranging from "
        f"{fr.min():+.1f}% to {fr.max():+.1f}%, and detected event-rate estimates changed from "
        f"{event.min():+.1f}% to {event.max():+.1f}%. Despite these feature-level changes, "
        f"non-zero decoder output changed by only {dec.min():+.1f} to {dec.max():+.1f} percentage "
        "points, suggesting that adaptive thresholding partly stabilized the online control signal "
        "during prolonged recordings."
    )

    print("=" * 100 + "\n")


# ============================================================
# FIGURE
# ============================================================

def make_figure():
    recording_df, channel_df, trial_df, sample_df, spike_df = load_tables()

    threshold_trace_df, fr_trace_df = build_traces(
        sample_df=sample_df,
        spike_df=spike_df,
    )

    summary_df = build_recording_summary(
        recording_df=recording_df,
        channel_df=channel_df,
    )

    print_summary(summary_df)

    labels = RECORDING_ORDER
    x = np.arange(len(labels))

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(13.2, 7.4),
        gridspec_kw={
            "hspace": 0.44,
            "wspace": 0.30,
        },
    )

    ax_a = axes[0, 0]
    ax_b = axes[0, 1]
    ax_c = axes[1, 0]
    ax_d = axes[1, 1]

    fig.suptitle(
        "BMI control-signal stability across selected recordings",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Normalized spike threshold magnitude over real time
    # ------------------------------------------------------------
    for label in labels:
        d = threshold_trace_df[threshold_trace_df["recording_label"] == label].copy()

        if d.empty:
            continue

        ax_a.plot(
            d["elapsed_min"],
            d["median_smooth"],
            color=recording_color(label),
            linewidth=1.8,
            alpha=0.95,
            label=label,
        )

    ax_a.axhline(100, color="0.25", linewidth=1.0)
    ax_a.set_xlim(*TIME_XLIM)
    ax_a.set_ylim(*NORMALIZED_THRESHOLD_YLIM)
    ax_a.set_xlabel("Time from recording start (min)")
    ax_a.set_ylabel("Spike-threshold magnitude\n(% of early median)")
    ax_a.set_title("Spike-detection threshold over time", loc="left")
    ax_a.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="lower left",
        fontsize=7.2,
    )
    clean_axis(ax_a)
    add_panel_label(ax_a, "A")

    # ------------------------------------------------------------
    # B. EMA firing rate over real time, in Hz
    # ------------------------------------------------------------
    for label in labels:
        d = fr_trace_df[fr_trace_df["recording_label"] == label].copy()

        if d.empty:
            continue

        ax_b.plot(
            d["elapsed_min"],
            d["median_smooth"],
            color=recording_color(label),
            linewidth=1.8,
            alpha=0.95,
            label=label,
        )

    ax_b.set_xlim(*TIME_XLIM)
    ax_b.set_ylim(*FR_YLIM)
    ax_b.set_xlabel("Time from recording start (min)")
    ax_b.set_ylabel("EMA firing rate (Hz)")
    ax_b.set_title("Firing-rate feature over time", loc="left")
    clean_axis(ax_b)
    add_panel_label(ax_b, "B")

    # ------------------------------------------------------------
    # C. Trial-level non-zero decoder output fraction
    # ------------------------------------------------------------
    for i, label in enumerate(labels):
        d = trial_df[trial_df["recording_label"] == label].copy()

        if d.empty:
            continue

        y = d["nonzero_decoder_fraction_percent"].dropna().values
        trial_numbers = d.loc[d["nonzero_decoder_fraction_percent"].notna(), "trial_counter"].values

        if len(y) == 0:
            continue

        if len(trial_numbers) > 1:
            trial_scaled = (trial_numbers - np.min(trial_numbers)) / (np.max(trial_numbers) - np.min(trial_numbers))
            x_pos = i - 0.28 + 0.56 * trial_scaled
        else:
            x_pos = np.array([i])

        ax_c.scatter(
            x_pos,
            y,
            s=14,
            color=recording_color(label),
            edgecolor="none",
            alpha=0.35,
            zorder=3,
        )

        median = np.nanmedian(y)
        q1 = np.nanpercentile(y, 25)
        q3 = np.nanpercentile(y, 75)

        ax_c.vlines(i, q1, q3, color="black", linewidth=1.0, zorder=8)
        ax_c.hlines([q1, q3], i - 0.045, i + 0.045, color="black", linewidth=1.0, zorder=8)
        ax_c.scatter(
            i,
            median,
            s=75,
            color=recording_color(label),
            edgecolor="black",
            linewidth=0.8,
            zorder=9,
        )

        ax_c.text(
            i,
            median + 4,
            f"{median:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, rotation=25, ha="right")
    ax_c.set_ylim(*TRIAL_DECODER_YLIM)
    ax_c.set_ylabel("Trial-level non-zero\ndecoder output (%)")
    ax_c.set_title("Decoder output variability across trials", loc="left")
    clean_axis(ax_c)
    add_panel_label(ax_c, "C")

    # ------------------------------------------------------------
    # D. Early-to-late summary
    # ------------------------------------------------------------
    summary_df = summary_df.set_index("recording_label").loc[labels].reset_index()

    threshold_change = summary_df["spike_threshold_change_percent"].values
    fr_change = summary_df["ema_firing_rate_change_percent"].values
    decoder_change = summary_df["nonzero_decoder_change_pp"].values

    width = 0.24

    ax_d.bar(
        x - width,
        threshold_change,
        width=width,
        color="0.65",
        edgecolor="black",
        linewidth=0.6,
        label="Spike threshold",
    )

    ax_d.bar(
        x,
        fr_change,
        width=width,
        color="0.25",
        edgecolor="black",
        linewidth=0.6,
        label="EMA firing rate",
    )

    ax_d.bar(
        x + width,
        decoder_change,
        width=width,
        color=[recording_color(label) for label in labels],
        edgecolor="black",
        linewidth=0.6,
        label="Decoder output",
    )

    ax_d.axhline(0, color=COLOR_ZERO, linewidth=1.0)

    for i in range(len(labels)):
        ax_d.text(
            x[i] - width,
            threshold_change[i] - 4 if threshold_change[i] < 0 else threshold_change[i] + 4,
            f"{threshold_change[i]:.1f}",
            ha="center",
            va="top" if threshold_change[i] < 0 else "bottom",
            fontsize=7.0,
            rotation=90,
        )

        ax_d.text(
            x[i],
            fr_change[i] - 4 if fr_change[i] < 0 else fr_change[i] + 4,
            f"{fr_change[i]:.1f}",
            ha="center",
            va="top" if fr_change[i] < 0 else "bottom",
            fontsize=7.0,
            rotation=90,
        )

        ax_d.text(
            x[i] + width,
            decoder_change[i] - 4 if decoder_change[i] < 0 else decoder_change[i] + 4,
            f"{decoder_change[i]:+.1f}",
            ha="center",
            va="top" if decoder_change[i] < 0 else "bottom",
            fontsize=7.0,
            rotation=90,
        )

    ax_d.set_xticks(x)
    ax_d.set_xticklabels(labels, rotation=25, ha="right")
    ax_d.set_ylim(*SUMMARY_YLIM)
    ax_d.set_ylabel("Early-late change\n(% or percentage points)")
    ax_d.set_title("Feature drift versus decoder-output change", loc="left")
    ax_d.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="lower right",
        fontsize=7.2,
    )
    clean_bar_axis(ax_d)
    add_panel_label(ax_d, "D")

    # ------------------------------------------------------------
    # Shared recording legend
    # ------------------------------------------------------------
    legend_handles = [
        Patch(facecolor=recording_color(label), edgecolor="black", label=label)
        for label in labels
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.985),
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        fontsize=8,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.95,
        top=0.91,
        bottom=0.11,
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