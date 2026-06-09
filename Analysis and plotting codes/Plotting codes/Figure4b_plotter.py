"""
Alternative Figure 4: Early vs late movement-aligned threshold-crossing distributions

This script creates a separate diagnostic version of the movement-aligned analysis.
It compares threshold-crossing timing around early and late movement events.

Purpose:
- Evaluate whether the distribution of neural threshold crossings around movement
  changes over the course of the experiment.
- Show the raster points from early and late movement events.
- Summarize those raster points with a Gaussian kernel density estimate.

Important interpretation:
This figure validates temporal alignment and temporal stability/change over the
recording. It does not prove causal movement encoding and does not use sorted spikes.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt


# ============================================================
# USER SETTINGS
# ============================================================
LA_RESULTS_PATH = Path(
    os.getenv(
        "LA_RESULTS_PATH",
        "./data/la_results"
    )
)

RUNTIME_TABLE_DIR = Path(
    os.getenv(
        "RUNTIME_TABLE_DIR",
        LA_RESULTS_PATH / "runtime_tables"
    )
)

RECORDING_BASENAME = os.getenv(
    "MOVEMENT_PSTH_EARLY_LATE_RECORDING_BASENAME",
    "example_recording"
)

MOTOR_CSV = Path(
    os.getenv(
        "MOVEMENT_PSTH_EARLY_LATE_MOTOR_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_motor_table.csv"
    )
)

H5_PATH = Path(
    os.getenv(
        "MOVEMENT_PSTH_EARLY_LATE_H5_PATH",
        LA_RESULTS_PATH / f"{RECORDING_BASENAME}.h5"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "MOVEMENT_PSTH_EARLY_LATE_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "figure_4b_outputs"
    )
)

FIGURE_BASENAME = os.getenv(
    "MOVEMENT_PSTH_EARLY_LATE_FIGURE_BASENAME",
    "figure_4_alternative_early_late_kde"
)
SAVE_DPI = 600

# Alignment window
PRE_TIME_S = 1.0
POST_TIME_S = 1.0

# Use only ACTIVE movement events
ACTIVE_ONLY = True

# Early and late event fractions
EARLY_FRACTION = 0.25
LATE_FRACTION = 0.25

# Raster settings
MAX_RASTER_EVENTS_PER_EPOCH = 60

# KDE settings
KDE_BANDWIDTH_S = 0.04
KDE_GRID_POINTS = 500

# Optional buffer guide lines
SHOW_BUFFER_GUIDE_LINES = True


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

COLOR_EARLY = "#3182bd"
COLOR_LATE = "#de2d26"
COLOR_EVENT = "0.25"
COLOR_BUFFER = "0.82"


# ============================================================
# BASIC HELPERS
# ============================================================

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


def require_columns(df, required, table_name):
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"{table_name} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def parse_h5_time_array(arr):
    return pd.to_datetime(read_str_array(arr), errors="coerce")


def h5_exists(h5, path):
    return path in h5


def subsample_events(event_list, max_events):
    if len(event_list) <= max_events:
        return event_list

    idx = np.linspace(0, len(event_list) - 1, max_events).astype(int)
    return [event_list[i] for i in idx]


# ============================================================
# DATA LOADING
# ============================================================

def load_motor_table(motor_csv):
    motor = pd.read_csv(motor_csv)

    require_columns(
        motor,
        ["t", "trial_state", "step_dir"],
        "motor_table",
    )

    motor["t"] = pd.to_datetime(motor["t"], errors="coerce")
    motor = motor.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    motor["step_dir"] = pd.to_numeric(motor["step_dir"], errors="coerce")

    if ACTIVE_ONLY:
        motor = motor[motor["trial_state"] == "ACTIVE"].copy()

    motor = motor.dropna(subset=["step_dir"]).reset_index(drop=True)

    return motor


def load_spike_data_from_h5(h5_path):
    """
    Load threshold-crossing samples and reconstruct sample-level crossing times.
    """
    with h5py.File(h5_path, "r") as h5:
        required = [
            "neural/spike_crossing_sample",
            "neural/spike_crossing_channel",
            "neural/raw_timestamps",
        ]

        missing = [path for path in required if not h5_exists(h5, path)]
        if missing:
            raise ValueError(
                "Missing required HDF5 datasets:\n" + "\n".join(missing)
            )

        sample_rate = float(h5["meta"].attrs["sample_rate"])
        samples_per_buffer = int(h5["meta"].attrs["samples_per_buffer"])
        num_channels = int(h5["meta"].attrs["num_channels"])

        selected_channels = h5["meta"].attrs.get("selected_channels", None)
        if selected_channels is not None:
            selected_channels = np.array(selected_channels).astype(int).tolist()

        spike_samples = h5["neural/spike_crossing_sample"][:].astype(int)
        spike_channels = h5["neural/spike_crossing_channel"][:].astype(int)

        raw_timestamps = parse_h5_time_array(h5["neural/raw_timestamps"][:])

    runtime_t0 = raw_timestamps[0]
    raw_time_s = (raw_timestamps - runtime_t0).total_seconds().to_numpy()

    buffer_idx = spike_samples // samples_per_buffer

    # The online detector logs the index before the downward crossing.
    # Add one sample to approximate the actual crossing sample.
    sample_idx = (spike_samples % samples_per_buffer) + 1
    sample_idx = np.minimum(sample_idx, samples_per_buffer - 1)

    valid = (
        (buffer_idx >= 0) &
        (buffer_idx < len(raw_time_s)) &
        np.isfinite(raw_time_s[buffer_idx])
    )

    buffer_idx = buffer_idx[valid]
    sample_idx = sample_idx[valid]
    spike_channels = spike_channels[valid]

    spike_time_s = raw_time_s[buffer_idx] + sample_idx / sample_rate

    return {
        "spike_time_s": spike_time_s,
        "spike_channel": spike_channels,
        "runtime_t0": runtime_t0,
        "sample_rate": sample_rate,
        "samples_per_buffer": samples_per_buffer,
        "buffer_duration_s": samples_per_buffer / sample_rate,
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "recording_duration_s": float(np.nanmax(raw_time_s) - np.nanmin(raw_time_s)),
    }


def align_motor_times_to_h5_clock(motor, runtime_t0):
    motor = motor.copy()
    motor["event_time_s"] = (motor["t"] - runtime_t0).dt.total_seconds()
    motor = motor.dropna(subset=["event_time_s"])
    return motor


# ============================================================
# ALIGNMENT AND KDE
# ============================================================

def split_early_late_events(motor, early_fraction=0.25, late_fraction=0.25):
    """
    Split movement events into early and late epochs based on movement order.
    """
    motor = motor.sort_values("event_time_s").reset_index(drop=True).copy()

    n_events = len(motor)
    if n_events < 4:
        raise ValueError("Too few movement events to split into early and late groups.")

    n_early = max(1, int(np.floor(n_events * early_fraction)))
    n_late = max(1, int(np.floor(n_events * late_fraction)))

    early = motor.iloc[:n_early].copy()
    late = motor.iloc[-n_late:].copy()

    early["epoch"] = "Early"
    late["epoch"] = "Late"

    return early, late


def collect_aligned_crossings(spike_times, event_times):
    """
    For each event, collect threshold-crossing times relative to movement onset.
    """
    aligned = []

    for event_t in event_times:
        start = event_t - PRE_TIME_S
        end = event_t + POST_TIME_S

        rel = spike_times[
            (spike_times >= start) &
            (spike_times <= end)
        ] - event_t

        aligned.append(rel)

    return aligned


def flatten_aligned_crossings(aligned):
    if len(aligned) == 0:
        return np.array([])

    non_empty = [x for x in aligned if len(x) > 0]
    if len(non_empty) == 0:
        return np.array([])

    return np.concatenate(non_empty)


def gaussian_kde_manual(values, grid, bandwidth_s):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.full_like(grid, np.nan, dtype=float)

    z = (grid[:, None] - values[None, :]) / bandwidth_s
    density = np.exp(-0.5 * z ** 2).sum(axis=1)
    density /= len(values) * bandwidth_s * np.sqrt(2 * np.pi)

    return density


def compute_epoch_kde(aligned):
    grid = np.linspace(-PRE_TIME_S, POST_TIME_S, KDE_GRID_POINTS)
    points = flatten_aligned_crossings(aligned)
    density = gaussian_kde_manual(points, grid, KDE_BANDWIDTH_S)

    if np.all(np.isnan(density)):
        peak_time = np.nan
        peak_density = np.nan
    else:
        peak_idx = np.nanargmax(density)
        peak_time = float(grid[peak_idx])
        peak_density = float(density[peak_idx])

    return grid, points, density, peak_time, peak_density


def baseline_post_rates(aligned):
    """
    Descriptive crossing rates:
    baseline = -1.0 to -0.5 s
    post = 0.0 to +0.5 s
    """
    baseline_rates = []
    post_rates = []

    for rel in aligned:
        baseline_count = np.sum((rel >= -1.0) & (rel < -0.5))
        post_count = np.sum((rel >= 0.0) & (rel < 0.5))

        baseline_rates.append(baseline_count / 0.5)
        post_rates.append(post_count / 0.5)

    if len(baseline_rates) == 0:
        return np.nan, np.nan, np.nan

    baseline = float(np.mean(baseline_rates))
    post = float(np.mean(post_rates))
    delta = post - baseline

    return baseline, post, delta


# ============================================================
# ANALYSIS METRICS
# ============================================================

def calculate_alternative_figure4_metrics(spike_data, early_motor, late_motor):
    rows = []

    for ch in range(spike_data["num_channels"]):
        hw = (
            spike_data["selected_channels"][ch]
            if spike_data["selected_channels"] is not None
            else np.nan
        )

        spike_times_ch = spike_data["spike_time_s"][
            spike_data["spike_channel"] == ch
        ]

        for epoch, motor_epoch in [("Early", early_motor), ("Late", late_motor)]:
            event_times = motor_epoch["event_time_s"].to_numpy()
            aligned = collect_aligned_crossings(spike_times_ch, event_times)

            grid, points, density, peak_time, peak_density = compute_epoch_kde(aligned)
            baseline, post, delta = baseline_post_rates(aligned)

            rows.append({
                "channel_index": ch,
                "hardware_channel": hw,
                "epoch": epoch,
                "n_movement_events": len(event_times),
                "n_aligned_crossings": len(points),
                "kde_bandwidth_s": KDE_BANDWIDTH_S,
                "kde_peak_time_s": peak_time,
                "kde_peak_density": peak_density,
                "baseline_rate_hz_minus1_to_minus0p5": baseline,
                "post_rate_hz_0_to_0p5": post,
                "post_minus_baseline_hz": delta,
                "full_recording_crossing_rate_hz": (
                    len(spike_times_ch) / spike_data["recording_duration_s"]
                    if spike_data["recording_duration_s"] > 0 else np.nan
                ),
            })

    metrics = pd.DataFrame(rows)

    # Add early-late differences per channel.
    diff_rows = []
    for ch, sub in metrics.groupby("channel_index"):
        early = sub[sub["epoch"] == "Early"]
        late = sub[sub["epoch"] == "Late"]

        if early.empty or late.empty:
            continue

        early = early.iloc[0]
        late = late.iloc[0]

        diff_rows.append({
            "channel_index": ch,
            "hardware_channel": early["hardware_channel"],
            "early_peak_time_s": early["kde_peak_time_s"],
            "late_peak_time_s": late["kde_peak_time_s"],
            "late_minus_early_peak_time_s": late["kde_peak_time_s"] - early["kde_peak_time_s"],
            "early_post_minus_baseline_hz": early["post_minus_baseline_hz"],
            "late_post_minus_baseline_hz": late["post_minus_baseline_hz"],
            "late_minus_early_post_minus_baseline_hz": (
                late["post_minus_baseline_hz"] - early["post_minus_baseline_hz"]
            ),
        })

    diff_metrics = pd.DataFrame(diff_rows)

    return metrics, diff_metrics


def print_alternative_figure4_summary(metrics, diff_metrics):
    print("\n================ EARLY VS LATE MOVEMENT-ALIGNED SUMMARY ================\n")

    for _, row in metrics.iterrows():
        hw = row["hardware_channel"]
        hw_text = f"hardware {int(hw)}" if pd.notna(hw) else "hardware unknown"

        print(f"Channel {int(row['channel_index'])} ({hw_text}), {row['epoch']}:")
        print(f"  Movement events: {int(row['n_movement_events'])}")
        print(f"  Aligned threshold crossings: {int(row['n_aligned_crossings'])}")
        print(f"  KDE peak time: {row['kde_peak_time_s']:.3f} s")
        print(
            f"  Baseline rate (-1.0 to -0.5 s): "
            f"{row['baseline_rate_hz_minus1_to_minus0p5']:.2f} Hz"
        )
        print(
            f"  Post-movement rate (0 to +0.5 s): "
            f"{row['post_rate_hz_0_to_0p5']:.2f} Hz"
        )
        print(f"  Post - baseline: {row['post_minus_baseline_hz']:.2f} Hz")
        print()

    if not diff_metrics.empty:
        print("Early-late differences:")
        for _, row in diff_metrics.iterrows():
            hw = row["hardware_channel"]
            hw_text = f"hardware {int(hw)}" if pd.notna(hw) else "hardware unknown"

            print(f"  Channel {int(row['channel_index'])} ({hw_text}):")
            print(
                f"    KDE peak shift, late - early: "
                f"{row['late_minus_early_peak_time_s']:.3f} s"
            )
            print(
                f"    Post-baseline change, late - early: "
                f"{row['late_minus_early_post_minus_baseline_hz']:.2f} Hz"
            )

    print()
    print("Interpretation note: these are threshold-crossing distributions, not spike-sorted unit PSTHs.")
    print("\n=======================================================================\n")


def save_alternative_figure4_metrics(metrics, diff_metrics, output_dir, basename):
    output_dir.mkdir(parents=True, exist_ok=True)

    path1 = output_dir / f"{basename}_epoch_metrics.csv"
    path2 = output_dir / f"{basename}_early_late_difference_metrics.csv"

    metrics.to_csv(path1, index=False)
    diff_metrics.to_csv(path2, index=False)

    print(f"[SAVED] {path1}")
    print(f"[SAVED] {path2}")


# ============================================================
# PLOTTING
# ============================================================

def add_buffer_guide_lines(ax, buffer_duration_s):
    if not SHOW_BUFFER_GUIDE_LINES:
        return

    xs = np.arange(-PRE_TIME_S, POST_TIME_S + buffer_duration_s, buffer_duration_s)

    for x in xs:
        ax.axvline(
            x,
            color=COLOR_BUFFER,
            linestyle=":",
            linewidth=0.5,
            zorder=0,
        )


def plot_early_late_raster(ax, early_aligned, late_aligned, title, buffer_duration_s):
    early_plot = subsample_events(early_aligned, MAX_RASTER_EVENTS_PER_EPOCH)
    late_plot = subsample_events(late_aligned, MAX_RASTER_EVENTS_PER_EPOCH)

    add_buffer_guide_lines(ax, buffer_duration_s)

    y = 1
    early_start_y = y

    for rel in early_plot:
        if len(rel) > 0:
            ax.vlines(
                rel,
                y - 0.35,
                y + 0.35,
                color=COLOR_EARLY,
                linewidth=0.45,
                alpha=0.85,
            )
        y += 1

    early_end_y = y
    gap = 8
    y += gap
    late_start_y = y

    for rel in late_plot:
        if len(rel) > 0:
            ax.vlines(
                rel,
                y - 0.35,
                y + 0.35,
                color=COLOR_LATE,
                linewidth=0.45,
                alpha=0.85,
            )
        y += 1

    ax.axvline(0, color=COLOR_EVENT, linestyle="--", linewidth=1.0)
    ax.axhline(late_start_y - gap / 2, color="0.65", linestyle=":", linewidth=0.8)

    ax.text(
        0.02,
        0.95,
        "Early",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=COLOR_EARLY,
        fontsize=8,
    )

    ax.text(
        0.02,
        0.47,
        "Late",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=COLOR_LATE,
        fontsize=8,
    )

    ax.set_xlim(-PRE_TIME_S, POST_TIME_S)
    ax.set_ylim(0, y + 1)
    ax.set_ylabel("Movement event")
    ax.set_title(title, loc="left", fontsize=10)

    clean_axis(ax)


def plot_early_late_kde(ax, early_aligned, late_aligned, title, buffer_duration_s):
    add_buffer_guide_lines(ax, buffer_duration_s)

    grid, early_points, early_density, early_peak, _ = compute_epoch_kde(early_aligned)
    _, late_points, late_density, late_peak, _ = compute_epoch_kde(late_aligned)

    ax.plot(
        grid,
        early_density,
        color=COLOR_EARLY,
        linewidth=1.7,
        label=f"Early crossings (n={len(early_points)})",
        zorder=4,
    )

    ax.plot(
        grid,
        late_density,
        color=COLOR_LATE,
        linewidth=1.7,
        label=f"Late crossings (n={len(late_points)})",
        zorder=4,
    )

    ax.axvline(0, color=COLOR_EVENT, linestyle="--", linewidth=1.0, label="Movement onset")

    if np.isfinite(early_peak):
        ax.axvline(
            early_peak,
            color=COLOR_EARLY,
            linestyle=":",
            linewidth=1.0,
            alpha=0.9,
            label=f"Early peak {early_peak:.2f} s",
        )

    if np.isfinite(late_peak):
        ax.axvline(
            late_peak,
            color=COLOR_LATE,
            linestyle=":",
            linewidth=1.0,
            alpha=0.9,
            label=f"Late peak {late_peak:.2f} s",
        )

    ax.set_xlim(-PRE_TIME_S, POST_TIME_S)
    ax.set_ylabel("Crossing density")
    ax.set_title(title, loc="left", fontsize=10)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        borderaxespad=0,
    )

    clean_axis(ax)


# ============================================================
# MAIN
# ============================================================

def make_alternative_figure_4(h5_path, motor_csv, output_dir, basename):
    spike_data = load_spike_data_from_h5(h5_path)
    motor = load_motor_table(motor_csv)
    motor = align_motor_times_to_h5_clock(motor, spike_data["runtime_t0"])

    if motor.empty:
        raise ValueError("No movement events available after filtering.")

    early_motor, late_motor = split_early_late_events(
        motor,
        early_fraction=EARLY_FRACTION,
        late_fraction=LATE_FRACTION,
    )

    metrics, diff_metrics = calculate_alternative_figure4_metrics(
        spike_data=spike_data,
        early_motor=early_motor,
        late_motor=late_motor,
    )

    print_alternative_figure4_summary(metrics, diff_metrics)
    save_alternative_figure4_metrics(metrics, diff_metrics, output_dir, basename)

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(11.2, 7.0),
        gridspec_kw={
            "wspace": 0.36,
            "hspace": 0.34,
        },
    )

    ax_raster_ch0, ax_kde_ch0 = axes[0]
    ax_raster_ch1, ax_kde_ch1 = axes[1]

    fig.suptitle(
        "Early versus late movement-aligned threshold-crossing distributions",
        x=0.10,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    axes_flat = [ax_raster_ch0, ax_kde_ch0, ax_raster_ch1, ax_kde_ch1]
    for ax, label in zip(axes_flat, ["A", "B", "C", "D"]):
        add_panel_label(ax, label)

    for ch, ax_raster, ax_kde in [
        (0, ax_raster_ch0, ax_kde_ch0),
        (1, ax_raster_ch1, ax_kde_ch1),
    ]:
        hw = (
            spike_data["selected_channels"][ch]
            if spike_data["selected_channels"] is not None
            else ch
        )

        spike_times_ch = spike_data["spike_time_s"][
            spike_data["spike_channel"] == ch
        ]

        early_aligned = collect_aligned_crossings(
            spike_times_ch,
            early_motor["event_time_s"].to_numpy(),
        )

        late_aligned = collect_aligned_crossings(
            spike_times_ch,
            late_motor["event_time_s"].to_numpy(),
        )

        plot_early_late_raster(
            ax=ax_raster,
            early_aligned=early_aligned,
            late_aligned=late_aligned,
            title=f"Raster, channel {hw}",
            buffer_duration_s=spike_data["buffer_duration_s"],
        )

        plot_early_late_kde(
            ax=ax_kde,
            early_aligned=early_aligned,
            late_aligned=late_aligned,
            title=f"Crossing-time KDE, channel {hw}",
            buffer_duration_s=spike_data["buffer_duration_s"],
        )

    ax_raster_ch1.set_xlabel("Time from movement onset (s)")
    ax_kde_ch1.set_xlabel("Time from movement onset (s)")

    fig.subplots_adjust(
        left=0.10,
        right=0.79,
        top=0.90,
        bottom=0.10,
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
    make_alternative_figure_4(
        h5_path=H5_PATH,
        motor_csv=MOTOR_CSV,
        output_dir=OUTPUT_DIR,
        basename=FIGURE_BASENAME,
    )