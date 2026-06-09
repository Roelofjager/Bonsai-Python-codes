"""
Figure 4: Movement-aligned neural activity PSTH

This script evaluates whether logged threshold-crossing events can be aligned
to Arduino-reported movement events. It creates raster plots and PSTHs for each
saved neural channel, aligned to movement onset.

The figure validates:
- that spike-crossing events can be reconstructed with sample-level timing
- that movement events from the motor table can be used as alignment events
- that neural activity can be analyzed before and after actuator events
- whether there is possible movement-related modulation in the recorded channels

Important interpretation:
This figure validates temporal alignment and possible movement-related changes
in threshold-crossing activity. It does not prove causal neural control and does
not claim spike sorting.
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
    "MOVEMENT_PSTH_RECORDING_BASENAME",
    "example_recording"
)

MOTOR_CSV = Path(
    os.getenv(
        "MOVEMENT_PSTH_MOTOR_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_motor_table.csv"
    )
)

H5_PATH = Path(
    os.getenv(
        "MOVEMENT_PSTH_H5_PATH",
        LA_RESULTS_PATH / f"{RECORDING_BASENAME}.h5"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "MOVEMENT_PSTH_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "figure_4_outputs"
    )
)

FIGURE_BASENAME = os.getenv(
    "MOVEMENT_PSTH_FIGURE_BASENAME",
    "figure_4_movement_aligned_psth"
)

SAVE_DPI = 600

# PSTH settings
PRE_TIME_S = 1.0
POST_TIME_S = 1.0
BIN_SIZE_S = 0.05

# Use only ACTIVE movements for the main analysis.
ACTIVE_ONLY = True

# Condition split:
# "direction" = forward vs backward
# "none" = all movements together
CONDITION_MODE = "direction"

# Minimum number of events per condition to show condition-specific PSTHs.
MIN_EVENTS_PER_CONDITION = 5

# Raster display
MAX_RASTER_EVENTS = 5000

# Optional smoothing for PSTH, in bins.
# 0 or 1 = no smoothing.
PSTH_SMOOTH_BINS = 0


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

COLOR_ALL = "black"
COLOR_FORWARD = "#2ca25f"
COLOR_BACKWARD = "#de2d26"
COLOR_EVENT = "0.25"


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


def moving_average(y, window_bins):
    if window_bins is None or window_bins <= 1:
        return y

    kernel = np.ones(int(window_bins)) / int(window_bins)
    return np.convolve(y, kernel, mode="same")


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

    if ACTIVE_ONLY and "trial_state" in motor.columns:
        motor = motor[motor["trial_state"] == "ACTIVE"].copy()

    motor = motor.dropna(subset=["step_dir"]).reset_index(drop=True)

    return motor


def load_spike_data_from_h5(h5_path):
    """
    Load spike-crossing samples and reconstruct sample-level spike times.

    The live acquisition script stored spike_crossing_sample as:
    buffer_index * samples_per_buffer + sample_index

    Raw buffer timestamps provide the wall-clock start time of each buffer.
    Therefore spike time is reconstructed as:
    raw_time_s[buffer_index] + sample_index / sample_rate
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
                "Missing required HDF5 datasets for PSTH:\n"
                + "\n".join(missing)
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

    if len(raw_timestamps) == 0:
        raise ValueError("No raw timestamps available in HDF5 file.")

    runtime_t0 = raw_timestamps.iloc[0] if hasattr(raw_timestamps, "iloc") else raw_timestamps[0]

    raw_time_s = (raw_timestamps - runtime_t0).total_seconds().to_numpy()

    buffer_idx = spike_samples // samples_per_buffer

    # Online detection stored index before downward crossing.
    # Add one sample to approximate the threshold-crossing sample.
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
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "recording_duration_s": float(np.nanmax(raw_time_s) - np.nanmin(raw_time_s)),
    }


def align_motor_times_to_h5_clock(motor, runtime_t0):
    """
    Convert motor timestamps to seconds relative to the HDF5 raw timestamp clock.

    This assumes motor_table timestamps and neural raw timestamps both come from
    the same Python datetime.now() wall-clock source, which is how the saving
    scripts logged these events.
    """
    motor = motor.copy()
    motor["event_time_s"] = (motor["t"] - runtime_t0).dt.total_seconds()
    motor = motor.dropna(subset=["event_time_s"])
    return motor


# ============================================================
# PSTH COMPUTATION
# ============================================================

def assign_conditions(motor):
    motor = motor.copy()

    if CONDITION_MODE == "none":
        motor["condition"] = "All movements"
        return motor

    if CONDITION_MODE == "direction":
        motor["condition"] = np.where(
            motor["step_dir"] > 0,
            "Forward",
            "Backward",
        )
        return motor

    raise ValueError(f"Unknown CONDITION_MODE: {CONDITION_MODE}")


def collect_aligned_spikes(spike_times, event_times):
    """
    For each event, collect spike times relative to event onset.
    Returns list of arrays, one array per event.
    """
    aligned = []

    for event_t in event_times:
        start = event_t - PRE_TIME_S
        end = event_t + POST_TIME_S

        rel_spikes = spike_times[
            (spike_times >= start) &
            (spike_times <= end)
        ] - event_t

        aligned.append(rel_spikes)

    return aligned


def compute_psth(aligned_spikes):
    """
    Compute PSTH in Hz from event-aligned spikes.
    """
    bin_edges = np.arange(-PRE_TIME_S, POST_TIME_S + BIN_SIZE_S, BIN_SIZE_S)
    bin_centers = bin_edges[:-1] + BIN_SIZE_S / 2

    if len(aligned_spikes) == 0:
        return bin_centers, np.full(len(bin_centers), np.nan)

    counts = np.zeros(len(bin_centers), dtype=float)

    for rel_spikes in aligned_spikes:
        hist, _ = np.histogram(rel_spikes, bins=bin_edges)
        counts += hist

    firing_rate_hz = counts / (len(aligned_spikes) * BIN_SIZE_S)
    firing_rate_hz = moving_average(firing_rate_hz, PSTH_SMOOTH_BINS)

    return bin_centers, firing_rate_hz


def subsample_events_for_raster(aligned_spikes, max_events):
    if len(aligned_spikes) <= max_events:
        return aligned_spikes

    idx = np.linspace(0, len(aligned_spikes) - 1, max_events).astype(int)
    return [aligned_spikes[i] for i in idx]


def baseline_post_comparison(aligned_spikes):
    """
    Compute descriptive baseline vs post-movement rates.

    Baseline: -1.0 to -0.5 s
    Post:      0.0 to +0.5 s
    """
    baseline_rates = []
    post_rates = []

    for rel_spikes in aligned_spikes:
        baseline_count = np.sum((rel_spikes >= -1.0) & (rel_spikes < -0.5))
        post_count = np.sum((rel_spikes >= 0.0) & (rel_spikes < 0.5))

        baseline_rates.append(baseline_count / 0.5)
        post_rates.append(post_count / 0.5)

    if len(baseline_rates) == 0:
        return np.nan, np.nan, np.nan

    baseline_mean = float(np.mean(baseline_rates))
    post_mean = float(np.mean(post_rates))
    delta = post_mean - baseline_mean

    return baseline_mean, post_mean, delta


# ============================================================
# ANALYSIS METRICS
# ============================================================

def calculate_figure4_metrics(spike_data, motor):
    rows = []

    for ch in range(spike_data["num_channels"]):
        spike_times_ch = spike_data["spike_time_s"][
            spike_data["spike_channel"] == ch
        ]

        for condition, sub in motor.groupby("condition"):
            event_times = sub["event_time_s"].to_numpy()

            aligned = collect_aligned_spikes(spike_times_ch, event_times)

            baseline_rate, post_rate, delta = baseline_post_comparison(aligned)

            rows.append({
                "channel_index": ch,
                "hardware_channel": (
                    spike_data["selected_channels"][ch]
                    if spike_data["selected_channels"] is not None
                    else np.nan
                ),
                "condition": condition,
                "n_events": len(event_times),
                "n_spikes_total_channel": len(spike_times_ch),
                "recording_duration_s": spike_data["recording_duration_s"],
                "mean_crossing_rate_full_recording_hz": (
                    len(spike_times_ch) / spike_data["recording_duration_s"]
                    if spike_data["recording_duration_s"] > 0 else np.nan
                ),
                "baseline_rate_hz_minus1_to_minus0p5": baseline_rate,
                "post_rate_hz_0_to_0p5": post_rate,
                "post_minus_baseline_hz": delta,
            })

    return pd.DataFrame(rows)


def print_figure4_summary(metrics_df):
    print("\n================ MOVEMENT-ALIGNED PSTH SUMMARY ================\n")

    if metrics_df.empty:
        print("No PSTH metrics available.")
        print("\n===============================================================\n")
        return

    for _, row in metrics_df.iterrows():
        hw = row["hardware_channel"]
        hw_text = f"hardware {int(hw)}" if pd.notna(hw) else "hardware unknown"

        print(
            f"Channel {int(row['channel_index'])} ({hw_text}), "
            f"{row['condition']}:"
        )

        print(
            f"  Events: {int(row['n_events'])} | "
            f"full-recording crossing rate: "
            f"{row['mean_crossing_rate_full_recording_hz']:.2f} Hz"
        )

        print(
            f"  Baseline rate (-1.0 to -0.5 s): "
            f"{row['baseline_rate_hz_minus1_to_minus0p5']:.2f} Hz"
        )

        print(
            f"  Post-movement rate (0 to +0.5 s): "
            f"{row['post_rate_hz_0_to_0p5']:.2f} Hz"
        )

        print(
            f"  Post - baseline: "
            f"{row['post_minus_baseline_hz']:.2f} Hz"
        )

        print()

    print("Interpretation note: these are threshold-crossing rates, not spike-sorted unit rates.")
    print("\n===============================================================\n")


def save_figure4_metrics(metrics_df, output_dir, basename):
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / f"{basename}_analysis_metrics.csv"
    metrics_df.to_csv(path, index=False)

    print(f"[SAVED] {path}")


# ============================================================
# PLOTTING
# ============================================================

def plot_raster(ax, aligned_spikes, color, title):
    aligned_plot = subsample_events_for_raster(aligned_spikes, MAX_RASTER_EVENTS)

    for i, rel_spikes in enumerate(aligned_plot):
        if len(rel_spikes) == 0:
            continue

        ax.vlines(
            rel_spikes,
            i + 0.5,
            i + 1.5,
            color=color,
            linewidth=0.45,
            alpha=0.85,
        )

    ax.axvline(0, color=COLOR_EVENT, linestyle="--", linewidth=1.0, label="Movement onset")
    ax.set_xlim(-PRE_TIME_S, POST_TIME_S)
    ax.set_ylim(0.5, len(aligned_plot) + 1.5)
    ax.set_ylabel("Event number")
    ax.set_title(title, loc="left", fontsize=10)
    clean_axis(ax)


def plot_psth(ax, condition_to_aligned, condition_to_color, title):
    plotted_any = False

    for condition, aligned in condition_to_aligned.items():
        if len(aligned) < MIN_EVENTS_PER_CONDITION:
            continue

        bin_centers, fr = compute_psth(aligned)

        ax.plot(
            bin_centers,
            fr,
            color=condition_to_color.get(condition, COLOR_ALL),
            linewidth=1.5,
            label=f"{condition} (n={len(aligned)})",
        )

        plotted_any = True

    if not plotted_any:
        all_aligned = []
        for aligned in condition_to_aligned.values():
            all_aligned.extend(aligned)

        bin_centers, fr = compute_psth(all_aligned)

        ax.plot(
            bin_centers,
            fr,
            color=COLOR_ALL,
            linewidth=1.5,
            label=f"All movements (n={len(all_aligned)})",
        )

    ax.axvline(0, color=COLOR_EVENT, linestyle="--", linewidth=1.0, label="Movement onset")
    ax.set_xlim(-PRE_TIME_S, POST_TIME_S)
    ax.set_ylabel("Crossing rate (Hz)")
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


def make_figure_4(h5_path, motor_csv, output_dir, basename):
    spike_data = load_spike_data_from_h5(h5_path)
    motor = load_motor_table(motor_csv)
    motor = align_motor_times_to_h5_clock(motor, spike_data["runtime_t0"])
    motor = assign_conditions(motor)

    if motor.empty:
        raise ValueError("No movement events available for PSTH after filtering.")

    metrics_df = calculate_figure4_metrics(spike_data, motor)
    print_figure4_summary(metrics_df)
    save_figure4_metrics(metrics_df, output_dir, basename)

    condition_to_color = {
        "Forward": COLOR_FORWARD,
        "Backward": COLOR_BACKWARD,
        "All movements": COLOR_ALL,
    }

    n_channels = spike_data["num_channels"]

    if n_channels < 2:
        raise ValueError("This plotting script expects at least two saved channels.")

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(11.2, 7.0),
        gridspec_kw={
            "wspace": 0.34,
            "hspace": 0.34,
        },
    )

    ax_raster_ch0, ax_psth_ch0 = axes[0]
    ax_raster_ch1, ax_psth_ch1 = axes[1]

    fig.suptitle(
        "Movement-aligned neural activity",
        x=0.13,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    axes_flat = [ax_raster_ch0, ax_psth_ch0, ax_raster_ch1, ax_psth_ch1]
    panel_labels = ["A", "B", "C", "D"]

    for ax, label in zip(axes_flat, panel_labels):
        add_panel_label(ax, label)

    for ch, ax_raster, ax_psth in [
        (0, ax_raster_ch0, ax_psth_ch0),
        (1, ax_raster_ch1, ax_psth_ch1),
    ]:
        hw = (
            spike_data["selected_channels"][ch]
            if spike_data["selected_channels"] is not None
            else ch
        )

        spike_times_ch = spike_data["spike_time_s"][
            spike_data["spike_channel"] == ch
        ]

        condition_to_aligned = {}

        for condition, sub in motor.groupby("condition"):
            event_times = sub["event_time_s"].to_numpy()
            condition_to_aligned[condition] = collect_aligned_spikes(
                spike_times_ch,
                event_times,
            )

        # For raster, show all movements together to keep it readable.
        all_aligned = []
        for aligned in condition_to_aligned.values():
            all_aligned.extend(aligned)

        plot_raster(
            ax=ax_raster,
            aligned_spikes=all_aligned,
            color="black",
            title=f"Raster, channel {hw}",
        )

        plot_psth(
            ax=ax_psth,
            condition_to_aligned=condition_to_aligned,
            condition_to_color=condition_to_color,
            title=f"PSTH, channel {hw}",
        )

    ax_raster_ch1.set_xlabel("Time from movement onset (s)")
    ax_psth_ch1.set_xlabel("Time from movement onset (s)")

    fig.subplots_adjust(
        left=0.10,
        right=0.82,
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
    make_figure_4(
        h5_path=H5_PATH,
        motor_csv=MOTOR_CSV,
        output_dir=OUTPUT_DIR,
        basename=FIGURE_BASENAME,
    )