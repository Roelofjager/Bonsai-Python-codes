"""
Reference comparison figure for censored random baseline BMI performance.

This script reads the output from Script 1:
- all_recordings_actual_trials_censored_z_scores.csv
- all_recordings_censored_random_baseline_summary.csv

It creates a six-panel figure similar to the main random-baseline figure, but only for:
- two selected main BMI recordings
- two reference recordings

Default comparison:
1. N1 Block 2
2. N2 Block 2
3. B1 Naive
4. BMIControl V2

Interpretation:
- Negative Z-score: faster than matched non-directed random baseline.
- Z-score around 0: similar to random baseline.
- Positive Z-score: slower than random baseline.

This figure is intended as a reference comparison, not as the main four-recording
closed-loop BMI performance figure.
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
        "BMI_RANDOM_BASELINE_TABLE_DIR",
        "./data/bmi_random_baseline_tables"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "BMI_RANDOM_BASELINE_REFERENCE_OUTPUT_DIR",
        TABLE_DIR / "figures"
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_BASENAME = os.getenv(
    "BMI_RANDOM_BASELINE_REFERENCE_FIGURE_BASENAME",
    "figure_bmi_random_baseline_reference_comparison"
)

SAVE_DPI = 700

# Change this list if you want a different comparison.
SELECTED_RECORDING_ORDER = [
    "N1 Block 2",
    "N2 Block 2",
    "B1 Naive",
    "N1 Best",
]

MAIN_RECORDINGS = [
    "N1 Block 2",
    "N2 Block 2",
]

REFERENCE_RECORDINGS = [
    "B1 Naive",
    "N1 Best",
]

Z_YLIM = (-6, 3)
Z_DIST_YLIM = (-6, 3)
FRACTION_YLIM = (0, 100)
TIME_YLIM = (0, 50)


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

    "B1 Naive": "#636363",
    "N1 Best": "#E6550D",
}

RECORDING_MARKERS = {
    "N1 Block 1": "o",
    "N1 Block 2": "o",

    "N2 Block 1": "s",
    "N2 Block 2": "s",

    "B1 Naive": "D",
    "N1 Best": "^",
}

COLOR_ZERO = "0.20"
COLOR_REF = "0.60"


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
    return RECORDING_COLORS.get(str(label), "black")


def recording_marker(label):
    return RECORDING_MARKERS.get(str(label), "o")


def load_tables():
    z_path = TABLE_DIR / "all_recordings_actual_trials_censored_z_scores.csv"
    summary_path = TABLE_DIR / "all_recordings_censored_random_baseline_summary.csv"

    if not z_path.exists():
        raise FileNotFoundError(f"Missing file:\n{z_path}")

    if not summary_path.exists():
        raise FileNotFoundError(f"Missing file:\n{summary_path}")

    z_df = pd.read_csv(z_path)
    summary_df = pd.read_csv(summary_path)

    available = sorted(z_df["recording_label"].dropna().unique())
    missing = [r for r in SELECTED_RECORDING_ORDER if r not in available]

    if missing:
        raise ValueError(
            "These selected recordings were not found in the CSV:\n"
            f"{missing}\n\n"
            "Available recordings are:\n"
            f"{available}\n\n"
            "This probably means Script 1 has not yet been rerun with these labels, "
            "or the recording_label is spelled differently."
        )

    z_df = z_df[z_df["recording_label"].isin(SELECTED_RECORDING_ORDER)].copy()
    summary_df = summary_df[summary_df["recording_label"].isin(SELECTED_RECORDING_ORDER)].copy()

    z_df["recording_label"] = pd.Categorical(
        z_df["recording_label"],
        categories=SELECTED_RECORDING_ORDER,
        ordered=True,
    )

    summary_df["recording_label"] = pd.Categorical(
        summary_df["recording_label"],
        categories=SELECTED_RECORDING_ORDER,
        ordered=True,
    )

    z_df = z_df.sort_values(["recording_label", "trial"]).reset_index(drop=True)
    summary_df = summary_df.sort_values("recording_label").reset_index(drop=True)

    z_df["recording_label"] = z_df["recording_label"].astype(str)
    summary_df["recording_label"] = summary_df["recording_label"].astype(str)

    # Create a within-recording trial index for cleaner trial-wise plotting.
    z_df["trial_index_within_recording"] = (
        z_df
        .groupby("recording_label", sort=False)
        .cumcount() + 1
    )

    return z_df, summary_df


def print_figure_summary(z_df, summary_df):
    print("\n" + "=" * 100)
    print("REFERENCE COMPARISON RANDOM BASELINE FIGURE SUMMARY")
    print("=" * 100)

    cols = [
        "analysis_group",
        "animal",
        "recording_label",
        "n_trials",
        "success_rate_percent",
        "observed_mean_censored_time_s",
        "simulated_mean_censored_time_s",
        "median_z",
        "q1_z",
        "q3_z",
        "frac_z_lt_0_percent",
        "frac_z_lt_minus1_percent",
        "frac_z_lt_minus1_96_percent",
    ]

    print("\n--- Recording-level values used in figure ---")
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n--- Selected recordings pooled descriptively ---")
    z = z_df["z_score_censored"].dropna()

    print(f"Selected recordings: {', '.join(SELECTED_RECORDING_ORDER)}")
    print(f"Total completed trials: {len(z_df)}")
    print(f"Valid Z-score trials: {len(z)}")
    print(f"Pooled descriptive median Z-score: {z.median():.3f}")
    print(f"Pooled descriptive IQR Z-score: {z.quantile(0.25):.3f} to {z.quantile(0.75):.3f}")
    print(f"Pooled descriptive fraction Z < 0: {100 * np.mean(z < 0):.1f}%")
    print(f"Pooled descriptive fraction Z < -1: {100 * np.mean(z < -1):.1f}%")
    print(f"Pooled descriptive fraction Z < -1.96: {100 * np.mean(z < -1.96):.1f}%")

    print("\nNote: pooled values are descriptive only. Use the recording-level values for interpretation.")
    print("=" * 100 + "\n")


# ============================================================
# PLOTTING
# ============================================================

def plot_trialwise_panel(ax, z_df, recording_labels, title):
    for label in recording_labels:
        d = z_df[z_df["recording_label"] == label].copy()
        d = d.sort_values("trial_index_within_recording")

        if d.empty:
            continue

        ax.plot(
            d["trial_index_within_recording"],
            d["z_score_censored"],
            marker=recording_marker(label),
            markersize=4.2,
            linewidth=1.1,
            color=recording_color(label),
            alpha=0.88,
            label=label,
            zorder=5,
        )

    ax.axhline(
        0,
        color=COLOR_ZERO,
        linestyle="-",
        linewidth=1.0,
        alpha=0.85,
        label="Random expectation",
    )

    ax.axhline(
        -1.96,
        color=COLOR_REF,
        linestyle="--",
        linewidth=0.9,
        alpha=0.85,
        label="±1.96",
    )

    ax.axhline(
        1.96,
        color=COLOR_REF,
        linestyle="--",
        linewidth=0.9,
        alpha=0.85,
    )

    ax.set_ylim(*Z_YLIM)
    ax.set_xlabel("Trial index within recording")
    ax.set_ylabel("Censored Z-score")
    ax.set_title(title, loc="left")
    clean_axis(ax)

    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="lower right",
        fontsize=7.2,
    )


def make_figure():
    z_df, summary_df = load_tables()
    print_figure_summary(z_df, summary_df)

    labels = summary_df["recording_label"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(13.2, 9.6),
        gridspec_kw={
            "height_ratios": [1.10, 1.00, 1.00],
            "hspace": 0.52,
            "wspace": 0.32,
        },
    )

    ax_a = axes[0, 0]
    ax_b = axes[0, 1]
    ax_c = axes[1, 0]
    ax_d = axes[1, 1]
    ax_e = axes[2, 0]
    ax_f = axes[2, 1]

    fig.suptitle(
        "BMI random-baseline performance in selected main and reference recordings",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Trial-wise Z-scores for selected main recordings
    # ------------------------------------------------------------
    plot_trialwise_panel(
        ax=ax_a,
        z_df=z_df,
        recording_labels=MAIN_RECORDINGS,
        title="Selected main BMI recordings",
    )
    add_panel_label(ax_a, "A")

    # ------------------------------------------------------------
    # B. Trial-wise Z-scores for reference recordings
    # ------------------------------------------------------------
    plot_trialwise_panel(
        ax=ax_b,
        z_df=z_df,
        recording_labels=REFERENCE_RECORDINGS,
        title="Reference recordings",
    )
    add_panel_label(ax_b, "B")

    # ------------------------------------------------------------
    # C. Trial-level Z-score distributions
    # ------------------------------------------------------------
    distribution_data = [
        z_df.loc[z_df["recording_label"] == label, "z_score_censored"].dropna().values
        for label in labels
    ]

    parts = ax_c.violinplot(
        distribution_data,
        positions=x,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )

    for i, body in enumerate(parts["bodies"]):
        label = labels[i]
        body.set_facecolor(recording_color(label))
        body.set_edgecolor("black")
        body.set_linewidth(0.7)
        body.set_alpha(0.50)

    rng = np.random.default_rng(42)

    for i, label in enumerate(labels):
        d = z_df.loc[z_df["recording_label"] == label, "z_score_censored"].dropna().values

        if len(d) == 0:
            continue

        jitter = rng.uniform(-0.13, 0.13, size=len(d))

        ax_c.scatter(
            np.full(len(d), i) + jitter,
            d,
            s=12,
            color=recording_color(label),
            edgecolor="none",
            alpha=0.38,
            zorder=3,
        )

        median = np.median(d)
        q1 = np.quantile(d, 0.25)
        q3 = np.quantile(d, 0.75)

        ax_c.vlines(i, q1, q3, color="black", linewidth=1.2, zorder=8)
        ax_c.hlines([q1, q3], i - 0.055, i + 0.055, color="black", linewidth=1.2, zorder=8)
        ax_c.scatter(
            i,
            median,
            s=70,
            color=recording_color(label),
            edgecolor="black",
            linewidth=0.8,
            zorder=9,
        )

    ax_c.axhline(0, color=COLOR_ZERO, linestyle="-", linewidth=1.0, alpha=0.85)
    ax_c.axhline(-1.96, color=COLOR_REF, linestyle="--", linewidth=0.9, alpha=0.85)
    ax_c.axhline(1.96, color=COLOR_REF, linestyle="--", linewidth=0.9, alpha=0.85)

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, rotation=25, ha="right")
    ax_c.set_ylim(*Z_DIST_YLIM)
    ax_c.set_ylabel("Censored Z-score")
    ax_c.set_title("Trial-level Z-score distributions", loc="left")
    clean_axis(ax_c)
    add_panel_label(ax_c, "C")

    # ------------------------------------------------------------
    # D. Median Z-score with IQR per recording
    # ------------------------------------------------------------
    med = summary_df["median_z"].values
    q1 = summary_df["q1_z"].values
    q3 = summary_df["q3_z"].values

    lower_err = med - q1
    upper_err = q3 - med

    bar_colors = [recording_color(label) for label in labels]

    ax_d.bar(
        x,
        med,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.7,
        width=0.65,
        zorder=4,
    )

    ax_d.errorbar(
        x,
        med,
        yerr=np.vstack([lower_err, upper_err]),
        fmt="none",
        ecolor="black",
        elinewidth=1.0,
        capsize=4,
        capthick=1.0,
        zorder=8,
    )

    for i, value in enumerate(med):
        va = "bottom" if value >= 0 else "top"
        offset = 0.12 if value >= 0 else -0.12

        ax_d.text(
            i,
            value + offset,
            f"{value:.2f}",
            ha="center",
            va=va,
            fontsize=8.0,
        )

    ax_d.axhline(0, color=COLOR_ZERO, linestyle="-", linewidth=1.0, alpha=0.85)
    ax_d.axhline(-1.96, color=COLOR_REF, linestyle="--", linewidth=0.9, alpha=0.85)
    ax_d.axhline(1.96, color=COLOR_REF, linestyle="--", linewidth=0.9, alpha=0.85)

    ax_d.set_xticks(x)
    ax_d.set_xticklabels(labels, rotation=25, ha="right")
    ax_d.set_ylim(*Z_DIST_YLIM)
    ax_d.set_ylabel("Median censored Z-score")
    ax_d.set_title("Recording-level median performance", loc="left")
    clean_bar_axis(ax_d)
    add_panel_label(ax_d, "D")

    # ------------------------------------------------------------
    # E. Fraction of trials faster than random
    # ------------------------------------------------------------
    frac_lt_0 = summary_df["frac_z_lt_0_percent"].values
    frac_lt_minus1 = summary_df["frac_z_lt_minus1_percent"].values

    width = 0.34

    ax_e.bar(
        x - width / 2,
        frac_lt_0,
        width=width,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.6,
        alpha=1.00,
        label="Z < 0",
    )

    ax_e.bar(
        x + width / 2,
        frac_lt_minus1,
        width=width,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.55,
        hatch="//",
        label="Z < -1",
    )

    for i in range(len(labels)):
        ax_e.text(
            x[i] - width / 2,
            frac_lt_0[i] + 2.0,
            f"{frac_lt_0[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )

        ax_e.text(
            x[i] + width / 2,
            frac_lt_minus1[i] + 2.0,
            f"{frac_lt_minus1[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )

    ax_e.axhline(50, color="0.45", linestyle=":", linewidth=0.9)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(labels, rotation=25, ha="right")
    ax_e.set_ylim(*FRACTION_YLIM)
    ax_e.set_ylabel("Trials faster than random (%)")
    ax_e.set_title("Fraction of trials faster than random baseline", loc="left")
    ax_e.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="upper left",
        fontsize=7.4,
    )
    clean_bar_axis(ax_e)
    add_panel_label(ax_e, "E")

    # ------------------------------------------------------------
    # F. Observed versus simulated censored time-to-home
    # ------------------------------------------------------------
    observed_mean = summary_df["observed_mean_censored_time_s"].values
    simulated_mean = summary_df["simulated_mean_censored_time_s"].values

    ax_f.bar(
        x - width / 2,
        observed_mean,
        width=width,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.6,
        alpha=1.00,
        label="Observed BMI",
    )

    ax_f.bar(
        x + width / 2,
        simulated_mean,
        width=width,
        color="0.75",
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
        label="Simulated random",
    )

    for i in range(len(labels)):
        ax_f.text(
            x[i] - width / 2,
            observed_mean[i] + 1.0,
            f"{observed_mean[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )

        ax_f.text(
            x[i] + width / 2,
            simulated_mean[i] + 1.0,
            f"{simulated_mean[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )

    ax_f.set_xticks(x)
    ax_f.set_xticklabels(labels, rotation=25, ha="right")
    ax_f.set_ylim(*TIME_YLIM)
    ax_f.set_ylabel("Mean censored\ntime-to-home (s)")
    ax_f.set_title("Observed and simulated censored time-to-home", loc="left")
    ax_f.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.92,
        loc="upper right",
        fontsize=7.4,
    )
    clean_bar_axis(ax_f)
    add_panel_label(ax_f, "F")

    # ------------------------------------------------------------
    # Shared legend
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