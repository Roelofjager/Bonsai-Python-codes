"""
Figure 3: Online neural processing validation

This script validates the online neural processing pipeline used during BMI
recordings. It visualizes how raw neural buffers were processed into threshold
crossings, firing-rate features, adaptive decoder thresholds, and decoder output.

The figure validates:
- that raw neural buffers were saved
- that the selected channels can be reconstructed from the HDF5 file
- that differentiated neural traces and spike thresholds are available
- that spike crossings were detected
- that EMA firing-rate features and adaptive thresholds were logged
- that decoder output can be aligned to these neural features

The figure is saved as PNG and PDF.
A compact analysis summary is printed and saved as CSV.

Important interpretation:
This figure validates online threshold-based spike-event detection and feature
extraction. It does not claim spike sorting or single-unit isolation.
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
    "NEURAL_PROCESSING_RECORDING_BASENAME",
    "example_recording"
)

RUNTIME_CSV = Path(
    os.getenv(
        "NEURAL_PROCESSING_RUNTIME_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_runtime_table.csv"
    )
)

MOTOR_CSV = Path(
    os.getenv(
        "NEURAL_PROCESSING_MOTOR_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_motor_table.csv"
    )
)

H5_PATH = Path(
    os.getenv(
        "NEURAL_PROCESSING_H5_PATH",
        LA_RESULTS_PATH / f"{RECORDING_BASENAME}.h5"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "NEURAL_PROCESSING_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "figure_3_outputs"
    )
)

FIGURE_BASENAME = os.getenv(
    "NEURAL_PROCESSING_FIGURE_BASENAME",
    "figure_3_online_neural_processing_validation"
)

SAVE_DPI = 700

# Choose which channel to show in raw/differentiated panels.
# These are channel indices in the saved 2-channel data, not hardware IDs.
EXAMPLE_CHANNEL_INDEX = 0

# Plotting window selection:
# "first_active" chooses a short window during the first ACTIVE trial.
# "manual" uses MANUAL_START_S and MANUAL_DURATION_S.
WINDOW_MODE = "manual"

MANUAL_START_S = 31.85
MANUAL_DURATION_S =0.5 

# Raw trace window length in seconds.
RAW_WINDOW_S = 0.5

# For firing-rate and decoder panels, use a wider window around the same period.
FEATURE_WINDOW_PADDING_S = 5.0

# Convert raw signal units for display.
# Use 1.0 if the saved values are already in the desired unit.
RAW_SCALE = 1.0
RAW_UNIT = "mV"

# Optional y-limits. Set to None for automatic scaling.
RAW_YLIM = None
DIFF_YLIM = None

# Buffer-start display in panels A and B
SHOW_BUFFER_STARTS = True
COLOR_BUFFER_START = "#3182bd"

# Label only every Nth buffer to avoid clutter.
# For short raw windows, 1 is usually fine.
LABEL_EVERY_N_BUFFER = 1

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

COLOR_RAW = "black"
COLOR_DIFF = "#4d4d4d"
COLOR_THRESHOLD = "#de2d26"
COLOR_SPIKES = "#de2d26"
COLOR_CH0 = "#1f77b4"
COLOR_CH1 = "#2ca25f"
COLOR_DECODER = "#54278f"

STATE_COLORS = {
    "CALIBRATING": "#dceaf7",
    "REST": "#eeeeee",
    "POSITIONING": "#fff1b8",
    "ACTIVE": "#dff2df",
}


# ============================================================
# BASIC HELPERS
# ============================================================

def require_columns(df, required, table_name):
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"{table_name} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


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


def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def parse_h5_time_array(arr):
    return pd.to_datetime(read_str_array(arr), errors="coerce")


def h5_exists(h5, path):
    return path in h5


def inspect_h5_structure(h5_path):
    """
    Print available HDF5 groups and datasets.
    Useful when a recording has a slightly different structure.
    """
    print("\n================ HDF5 STRUCTURE ================\n")

    with h5py.File(h5_path, "r") as h5:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"[DATASET] {name} shape={obj.shape} dtype={obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"[GROUP]   {name}")

        h5.visititems(visitor)

    print("\n================================================\n")

def deduplicate_legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h

    if unique:
        ax.legend(unique.values(), unique.keys(), **kwargs)

# ============================================================
# DATA LOADING
# ============================================================

def load_runtime_table(runtime_csv):
    runtime = pd.read_csv(runtime_csv)

    required = [
        "t",
        "trial_counter",
        "trial_state",
        "decision",
        "ema_fr_ch0",
        "ema_fr_ch1",
        "thr_hi_ch0",
        "thr_hi_ch1",
        "thr_lo_ch0",
        "thr_lo_ch1",
    ]

    require_columns(runtime, required, "runtime_table")

    runtime["t"] = pd.to_datetime(runtime["t"], errors="coerce")
    runtime = runtime.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    if runtime.empty:
        raise ValueError("runtime_table contains no valid timestamps.")

    t0 = runtime["t"].iloc[0]
    runtime["time_s"] = (runtime["t"] - t0).dt.total_seconds()
    runtime["trial_state"] = runtime["trial_state"].astype(str)

    return runtime

def load_motor_table(motor_csv, runtime_t0):
    motor = pd.read_csv(motor_csv)

    require_columns(
        motor,
        ["t", "step_dir", "step_pos"],
        "motor_table",
    )

    motor["t"] = pd.to_datetime(motor["t"], errors="coerce")
    motor = motor.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    motor["time_s"] = (motor["t"] - runtime_t0).dt.total_seconds()

    return motor


def load_h5_neural_data(h5_path, runtime_t0):
    """
    Load raw neural buffers, raw timestamps, spike thresholds, and spike crossings.

    Raw buffer shape in the live acquisition script is:
    n_buffers x (samples_per_buffer * n_channels)

    The script reshapes it to:
    n_buffers x samples_per_buffer x n_channels
    """
    with h5py.File(h5_path, "r") as h5:
        if not h5_exists(h5, "neural/raw_buffers"):
            inspect_h5_structure(h5_path)
            raise ValueError("Required HDF5 dataset missing: /neural/raw_buffers")

        if not h5_exists(h5, "neural/raw_timestamps"):
            inspect_h5_structure(h5_path)
            raise ValueError("Required HDF5 dataset missing: /neural/raw_timestamps")

        raw_buffers = h5["neural/raw_buffers"][:]
        raw_timestamps = parse_h5_time_array(h5["neural/raw_timestamps"][:])

        sample_rate = float(h5["meta"].attrs.get("sample_rate", np.nan))
        samples_per_buffer = int(h5["meta"].attrs.get("samples_per_buffer", np.nan))
        num_channels = int(h5["meta"].attrs.get("num_channels", np.nan))

        selected_channels = h5["meta"].attrs.get("selected_channels", None)

        if selected_channels is not None:
            selected_channels = np.array(selected_channels).astype(int).tolist()

        if not np.isfinite(sample_rate):
            raise ValueError("Could not read sample_rate from HDF5 metadata.")

        if samples_per_buffer <= 0:
            raise ValueError("Could not read samples_per_buffer from HDF5 metadata.")

        if num_channels <= 0:
            raise ValueError("Could not read num_channels from HDF5 metadata.")

        expected_flat = samples_per_buffer * num_channels

        if raw_buffers.ndim == 3:
            # New recommended format:
            # n_buffers x samples_per_buffer x num_channels
            if raw_buffers.shape[1] == samples_per_buffer and raw_buffers.shape[2] == num_channels:
                raw_buffers = raw_buffers.astype(np.float32, copy=True)

            # Safety option in case a file was saved as:
            # n_buffers x num_channels x samples_per_buffer
            elif raw_buffers.shape[1] == num_channels and raw_buffers.shape[2] == samples_per_buffer:
                raw_buffers = np.transpose(raw_buffers, (0, 2, 1)).astype(np.float32, copy=True)

            else:
                raise ValueError(
                    "Unexpected 3D raw buffer shape.\n"
                    f"raw_buffers.shape = {raw_buffers.shape}\n"
                    f"Expected either "
                    f"(n_buffers, {samples_per_buffer}, {num_channels}) "
                    f"or (n_buffers, {num_channels}, {samples_per_buffer})."
                )

        elif raw_buffers.ndim == 2:
            # Legacy flat format.
            # Prefer metadata if present, otherwise assume old corrected layout.
            raw_buffer_layout = h5["meta"].attrs.get("raw_buffer_layout", "channels_by_samples")

            if isinstance(raw_buffer_layout, bytes):
                raw_buffer_layout = raw_buffer_layout.decode()

            if raw_buffers.shape[1] != expected_flat:
                raise ValueError(
                    "Unexpected flat raw buffer shape.\n"
                    f"raw_buffers.shape = {raw_buffers.shape}\n"
                    f"Expected second dimension = {expected_flat}"
                )

            if raw_buffer_layout == "channels_by_samples":
                raw_buffers = raw_buffers.reshape(
                    raw_buffers.shape[0],
                    num_channels,
                    samples_per_buffer,
                )
                raw_buffers = np.transpose(raw_buffers, (0, 2, 1)).astype(np.float32, copy=True)

            elif raw_buffer_layout == "samples_by_channels":
                raw_buffers = raw_buffers.reshape(
                    raw_buffers.shape[0],
                    samples_per_buffer,
                    num_channels,
                ).astype(np.float32, copy=True)

            else:
                raise ValueError(f"Unknown raw_buffer_layout: {raw_buffer_layout}")

        else:
            raise ValueError(f"Unexpected raw_buffers shape: {raw_buffers.shape}")

        # Convert raw timestamps to seconds relative to runtime t0.
        raw_time_s = (raw_timestamps - runtime_t0).total_seconds().to_numpy()

        # Spike threshold per buffer and channel.
        spike_threshold = None
        if h5_exists(h5, "neural/spike_threshold"):
            spike_threshold = h5["neural/spike_threshold"][:]

        # Spike crossings.
        spike_crossing_sample = np.array([], dtype=int)
        spike_crossing_channel = np.array([], dtype=int)

        if h5_exists(h5, "neural/spike_crossing_sample"):
            spike_crossing_sample = h5["neural/spike_crossing_sample"][:].astype(int)

        if h5_exists(h5, "neural/spike_crossing_channel"):
            spike_crossing_channel = h5["neural/spike_crossing_channel"][:].astype(int)

    return {
        "raw_buffers": raw_buffers,
        "raw_time_s": raw_time_s,
        "sample_rate": sample_rate,
        "samples_per_buffer": samples_per_buffer,
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "spike_threshold": spike_threshold,
        "spike_crossing_sample": spike_crossing_sample,
        "spike_crossing_channel": spike_crossing_channel,
    }

# ============================================================
# BUFFER START MARKERS
# ============================================================

def get_buffer_starts_in_window(neural, start_s, end_s):
    """
    Get raw neural buffer start times within the selected raw-trace window.

    These are based on /neural/raw_timestamps and show where each saved
    neural buffer begins.
    """
    raw_time_s = np.asarray(neural["raw_time_s"], dtype=float)

    in_window = (
        (raw_time_s >= start_s) &
        (raw_time_s <= end_s)
    )

    buffer_idx = np.where(in_window)[0]
    buffer_start_s = raw_time_s[in_window]

    return pd.DataFrame({
        "buffer_idx": buffer_idx,
        "buffer_start_s": buffer_start_s,
        "plot_time_s": buffer_start_s - start_s,
    })


def add_buffer_start_markers(ax, buffer_starts):
    """
    Add vertical markers for neural buffer starts.
    """
    if buffer_starts is None or buffer_starts.empty:
        return

    ymin, ymax = ax.get_ylim()

    for i, (_, row) in enumerate(buffer_starts.iterrows()):
        x = row["plot_time_s"]
        buffer_idx = int(row["buffer_idx"])

        ax.axvline(
            x,
            color=COLOR_BUFFER_START,
            linestyle=":",
            linewidth=0.9,
            alpha=0.75,
            zorder=9,
            label="Buffer start" if i == 0 else None,
        )

        if i % LABEL_EVERY_N_BUFFER == 0:
            ax.text(
                x,
                ymax - 0.04 * (ymax - ymin),
                f"B{buffer_idx}",
                rotation=90,
                va="top",
                ha="right",
                fontsize=7,
                color=COLOR_BUFFER_START,
                alpha=0.9,
                zorder=10,
            )

# ============================================================
# WINDOW SELECTION AND TRACE EXTRACTION
# ============================================================

def choose_example_window(runtime, raw_time_s):
    """
    Choose a short example window for raw trace visualization.

    The preferred window starts during the first ACTIVE phase that overlaps
    with available raw neural buffers.
    """
    if WINDOW_MODE == "manual":
        start_s = float(MANUAL_START_S)
        end_s = start_s + float(MANUAL_DURATION_S)
        return start_s, end_s

    if WINDOW_MODE != "first_active":
        raise ValueError(f"Unknown WINDOW_MODE: {WINDOW_MODE}")

    raw_min = np.nanmin(raw_time_s)
    raw_max = np.nanmax(raw_time_s)

    active = runtime[runtime["trial_state"] == "ACTIVE"].copy()
    active = active[
        (active["time_s"] >= raw_min) &
        (active["time_s"] <= raw_max)
    ]

    if active.empty:
        print("[WARNING] No ACTIVE samples overlapping raw neural data. Falling back to first raw window.")
        start_s = float(raw_min)
        end_s = start_s + RAW_WINDOW_S
        return start_s, end_s

    start_s = float(active["time_s"].iloc[0])
    end_s = start_s + RAW_WINDOW_S

    if end_s > raw_max:
        end_s = raw_max
        start_s = max(raw_min, end_s - RAW_WINDOW_S)

    return start_s, end_s


def reconstruct_channel_trace(neural, start_s, end_s, ch_idx):
    """
    Reconstruct a continuous trace for one channel between start_s and end_s.

    Uses raw buffer start timestamps and sample rate to assign a timestamp to
    every sample in selected buffers.
    """
    raw_buffers = neural["raw_buffers"]
    raw_time_s = neural["raw_time_s"]
    sample_rate = neural["sample_rate"]
    samples_per_buffer = neural["samples_per_buffer"]

    buffer_duration_s = samples_per_buffer / sample_rate

    buffer_mask = (
        (raw_time_s + buffer_duration_s >= start_s) &
        (raw_time_s <= end_s)
    )

    buffer_indices = np.where(buffer_mask)[0]

    if len(buffer_indices) == 0:
        raise ValueError("No raw neural buffers found in selected window.")

    times = []
    values = []
    thresholds = []
    buffer_ids = []

    for b in buffer_indices:
        t_start = raw_time_s[b]
        sample_times = t_start + np.arange(samples_per_buffer) / sample_rate

        keep = (sample_times >= start_s) & (sample_times <= end_s)

        trace = raw_buffers[b, :, ch_idx].astype(float) * RAW_SCALE

        times.append(sample_times[keep])
        values.append(trace[keep])

        if neural["spike_threshold"] is not None:
            thr_val = neural["spike_threshold"][b, ch_idx] * RAW_SCALE
        else:
            thr_val = np.nan

        thresholds.append(np.full(np.sum(keep), thr_val))
        buffer_ids.append(np.full(np.sum(keep), b, dtype=int))

    times = np.concatenate(times)
    values = np.concatenate(values)
    thresholds = np.concatenate(thresholds)
    buffer_ids = np.concatenate(buffer_ids)

    # Remove possible non-monotonic duplicates from overlapping or repeated buffers.
    order = np.argsort(times)

    return {
        "time_s": times[order],
        "trace": values[order],
        "threshold": thresholds[order],
        "buffer_id": buffer_ids[order],
    }


def differentiate_signal(trace):
    trace = np.asarray(trace, dtype=float)
    return np.diff(trace, prepend=trace[0])


def get_spikes_in_window(neural, start_s, end_s, ch_idx):
    """
    Convert spike_crossing_sample to approximate time in seconds.

    In the saving code, spike_crossing_sample is computed as:
    current_raw_buffer_index * samples_per_buffer + sample_index

    Therefore:
    buffer_index = spike_sample // samples_per_buffer
    sample_index = spike_sample % samples_per_buffer
    spike_time = raw_time_s[buffer_index] + sample_index / sample_rate

    This is better than spike_crossing_time when all spikes in a buffer share
    the same wall-clock timestamp.
    """
    spike_samples = neural["spike_crossing_sample"]
    spike_channels = neural["spike_crossing_channel"]

    if len(spike_samples) == 0 or len(spike_channels) == 0:
        return np.array([])

    keep_ch = spike_channels == ch_idx
    spike_samples = spike_samples[keep_ch]

    if len(spike_samples) == 0:
        return np.array([])

    samples_per_buffer = neural["samples_per_buffer"]
    sample_rate = neural["sample_rate"]
    raw_time_s = neural["raw_time_s"]

    buffer_idx = spike_samples // samples_per_buffer

    # The online detector logs the index before the downward crossing:
    # (trace_diff[:-1] > thr) & (trace_diff[1:] <= thr)
    # Therefore +1 gives the approximate sample where the signal crosses threshold.
    sample_idx = (spike_samples % samples_per_buffer) + 1
    sample_idx = np.minimum(sample_idx, samples_per_buffer - 1)

    valid = (
        (buffer_idx >= 0) &
        (buffer_idx < len(raw_time_s)) &
        np.isfinite(raw_time_s[buffer_idx])
    )

    buffer_idx = buffer_idx[valid]
    sample_idx = sample_idx[valid]

    spike_time_s = raw_time_s[buffer_idx] + sample_idx / sample_rate
    spike_time_s = spike_time_s[
        (spike_time_s >= start_s) &
        (spike_time_s <= end_s)
    ]

    return spike_time_s


def add_state_background_runtime(ax, runtime, start_s, end_s, alpha=0.18):
    """
    Add state background shading for feature panels.
    """
    sub = runtime[(runtime["time_s"] >= start_s) & (runtime["time_s"] <= end_s)].copy()

    if sub.empty:
        return

    change_id = (sub["trial_state"] != sub["trial_state"].shift()).cumsum()

    for _, state_sub in sub.groupby(change_id):
        state = str(state_sub["trial_state"].iloc[0])
        s = float(state_sub["time_s"].iloc[0] - start_s)
        e = float(state_sub["time_s"].iloc[-1] - start_s)

        if e <= s:
            e = s + 1e-6

        ax.axvspan(
            s,
            e,
            color=STATE_COLORS.get(state, "#ffffff"),
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


# ============================================================
# ANALYSIS METRICS
# ============================================================

def calculate_figure3_metrics(runtime, motor, neural, example_start_s, example_end_s):
    metrics = {}

    sample_rate = neural["sample_rate"]
    samples_per_buffer = neural["samples_per_buffer"]
    buffer_duration_s = samples_per_buffer / sample_rate

    raw_time_s = np.asarray(neural["raw_time_s"], dtype=float)
    raw_time_valid = raw_time_s[np.isfinite(raw_time_s)]

    metrics["sample_rate_hz"] = sample_rate
    metrics["samples_per_buffer"] = samples_per_buffer
    metrics["buffer_duration_s"] = buffer_duration_s
    metrics["buffer_duration_ms"] = buffer_duration_s * 1000

    metrics["n_raw_buffers"] = neural["raw_buffers"].shape[0]
    metrics["n_channels_saved"] = neural["num_channels"]

    selected_channels = neural["selected_channels"]
    metrics["selected_channels"] = (
        ",".join(map(str, selected_channels))
        if selected_channels is not None else ""
    )

    # ------------------------------------------------------------
    # Raw buffer timing and completeness
    # ------------------------------------------------------------
    metrics["n_raw_timestamps"] = len(raw_time_s)
    metrics["n_valid_raw_timestamps"] = len(raw_time_valid)
    metrics["n_invalid_raw_timestamps"] = int(len(raw_time_s) - len(raw_time_valid))

    if len(raw_time_valid) >= 2:
        raw_time_sorted = np.sort(raw_time_valid)
        raw_intervals = np.diff(raw_time_sorted)

        # Covered duration includes the duration of the final buffer.
        raw_duration_s = raw_time_sorted[-1] - raw_time_sorted[0] + buffer_duration_s

        expected_buffers = int(np.round(raw_duration_s / buffer_duration_s))
        expected_buffers = max(expected_buffers, 1)

        metrics["raw_buffer_start_s"] = float(raw_time_sorted[0])
        metrics["raw_buffer_end_s"] = float(raw_time_sorted[-1])
        metrics["raw_buffer_covered_duration_s"] = float(raw_duration_s)
        metrics["expected_raw_buffers_from_duration"] = expected_buffers
        metrics["raw_buffer_completeness_percent"] = (
            100 * metrics["n_raw_buffers"] / expected_buffers
        )

        metrics["median_raw_buffer_interval_s"] = float(np.median(raw_intervals))
        metrics["median_raw_buffer_interval_ms"] = float(np.median(raw_intervals) * 1000)
        metrics["median_raw_buffer_interval_error_ms"] = float(
            np.median(np.abs(raw_intervals - buffer_duration_s)) * 1000
        )

        # Count unusually large gaps.
        metrics["n_large_raw_buffer_gaps"] = int(np.sum(raw_intervals > 1.5 * buffer_duration_s))
        metrics["max_raw_buffer_gap_s"] = float(np.max(raw_intervals))
    else:
        metrics["raw_buffer_start_s"] = np.nan
        metrics["raw_buffer_end_s"] = np.nan
        metrics["raw_buffer_covered_duration_s"] = np.nan
        metrics["expected_raw_buffers_from_duration"] = np.nan
        metrics["raw_buffer_completeness_percent"] = np.nan
        metrics["median_raw_buffer_interval_s"] = np.nan
        metrics["median_raw_buffer_interval_ms"] = np.nan
        metrics["median_raw_buffer_interval_error_ms"] = np.nan
        metrics["n_large_raw_buffer_gaps"] = np.nan
        metrics["max_raw_buffer_gap_s"] = np.nan

    # ------------------------------------------------------------
    # Runtime / trial-state samples
    # ------------------------------------------------------------
    metrics["n_runtime_samples"] = len(runtime)

    for state in ["CALIBRATING", "REST", "POSITIONING", "ACTIVE"]:
        metrics[f"n_runtime_samples_{state.lower()}"] = int(
            (runtime["trial_state"] == state).sum()
        )

    # Firing-rate sample count.
    fr_cols = [c for c in runtime.columns if c.startswith("ema_fr_ch")]
    if fr_cols:
        fr_valid = runtime[fr_cols].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        metrics["n_firing_rate_samples"] = int(fr_valid.sum())
    else:
        metrics["n_firing_rate_samples"] = 0

    # Adaptive threshold sample count.
    # Count only samples where all high/low thresholds are finite and non-zero.
    thr_cols = [
        c for c in runtime.columns
        if c.startswith("thr_hi_ch") or c.startswith("thr_lo_ch")
    ]

    if thr_cols:
        thr_values = runtime[thr_cols].apply(pd.to_numeric, errors="coerce")
        thr_valid = thr_values.notna().all(axis=1) & (thr_values.abs().sum(axis=1) > 0)
        metrics["n_adaptive_threshold_samples"] = int(thr_valid.sum())
    else:
        metrics["n_adaptive_threshold_samples"] = 0

    # ------------------------------------------------------------
    # Decoder output
    # ------------------------------------------------------------
    decision = pd.to_numeric(runtime["decision"], errors="coerce").fillna(0)
    metrics["n_decision_samples"] = len(decision)
    metrics["n_nonzero_decoder_samples"] = int((decision != 0).sum())
    metrics["pct_nonzero_decoder_samples"] = (
        100 * (decision != 0).sum() / len(decision)
        if len(decision) else np.nan
    )

    active = runtime[runtime["trial_state"] == "ACTIVE"].copy()
    metrics["n_active_runtime_samples"] = len(active)

    if len(active) > 0:
        active_decision = pd.to_numeric(active["decision"], errors="coerce").fillna(0)
        metrics["n_nonzero_decoder_samples_active"] = int((active_decision != 0).sum())
        metrics["pct_nonzero_decoder_samples_active"] = (
            100 * (active_decision != 0).sum() / len(active_decision)
        )

        metrics["n_decoder_negative_active"] = int((active_decision < 0).sum())
        metrics["n_decoder_zero_active"] = int((active_decision == 0).sum())
        metrics["n_decoder_positive_active"] = int((active_decision > 0).sum())
    else:
        metrics["n_nonzero_decoder_samples_active"] = 0
        metrics["pct_nonzero_decoder_samples_active"] = np.nan
        metrics["n_decoder_negative_active"] = 0
        metrics["n_decoder_zero_active"] = 0
        metrics["n_decoder_positive_active"] = 0

    # Decoder state transitions.
    decision_array = decision.to_numpy()
    if len(decision_array) >= 2:
        metrics["n_decoder_state_changes"] = int(np.sum(decision_array[1:] != decision_array[:-1]))
    else:
        metrics["n_decoder_state_changes"] = 0

    # ------------------------------------------------------------
    # Motor-event summary
    # ------------------------------------------------------------
    metrics["n_motor_steps"] = len(motor)

    if len(motor) > 0:
        step_dir = pd.to_numeric(motor["step_dir"], errors="coerce")
        metrics["n_motor_forward_steps"] = int((step_dir > 0).sum())
        metrics["n_motor_backward_steps"] = int((step_dir < 0).sum())

        if "trial_state" in motor.columns:
            metrics["n_motor_steps_active"] = int((motor["trial_state"] == "ACTIVE").sum())
        else:
            metrics["n_motor_steps_active"] = np.nan

        if "toward_target" in motor.columns:
            toward = motor["toward_target"].astype(bool)
            metrics["n_motor_steps_toward_target"] = int(toward.sum())
            metrics["pct_motor_steps_toward_target"] = 100 * toward.sum() / len(motor)
        else:
            metrics["n_motor_steps_toward_target"] = np.nan
            metrics["pct_motor_steps_toward_target"] = np.nan
    else:
        metrics["n_motor_forward_steps"] = 0
        metrics["n_motor_backward_steps"] = 0
        metrics["n_motor_steps_active"] = 0
        metrics["n_motor_steps_toward_target"] = 0
        metrics["pct_motor_steps_toward_target"] = np.nan

    # ------------------------------------------------------------
    # Firing-rate, threshold, and crossing metrics per channel
    # ------------------------------------------------------------
    if len(raw_time_valid) >= 2:
        recording_duration_s = raw_time_valid.max() - raw_time_valid.min() + buffer_duration_s
    else:
        recording_duration_s = np.nan

    metrics["recording_duration_for_crossing_rate_s"] = recording_duration_s

    for ch in range(neural["num_channels"]):
        fr_col = f"ema_fr_ch{ch}"
        hi_col = f"thr_hi_ch{ch}"
        lo_col = f"thr_lo_ch{ch}"

        if fr_col in runtime.columns:
            fr = pd.to_numeric(runtime[fr_col], errors="coerce").dropna()
            metrics[f"n_ema_fr_samples_ch{ch}"] = int(len(fr))
            metrics[f"mean_ema_fr_ch{ch}_hz"] = float(fr.mean()) if len(fr) else np.nan
            metrics[f"median_ema_fr_ch{ch}_hz"] = float(fr.median()) if len(fr) else np.nan
            metrics[f"min_ema_fr_ch{ch}_hz"] = float(fr.min()) if len(fr) else np.nan
            metrics[f"max_ema_fr_ch{ch}_hz"] = float(fr.max()) if len(fr) else np.nan
        else:
            metrics[f"n_ema_fr_samples_ch{ch}"] = 0
            metrics[f"mean_ema_fr_ch{ch}_hz"] = np.nan
            metrics[f"median_ema_fr_ch{ch}_hz"] = np.nan
            metrics[f"min_ema_fr_ch{ch}_hz"] = np.nan
            metrics[f"max_ema_fr_ch{ch}_hz"] = np.nan

        if hi_col in runtime.columns:
            hi = pd.to_numeric(runtime[hi_col], errors="coerce")
            hi = hi[(hi.notna()) & (hi != 0)]
            metrics[f"n_thr_hi_samples_ch{ch}"] = int(len(hi))
            metrics[f"median_thr_hi_ch{ch}_hz"] = float(hi.median()) if len(hi) else np.nan
            metrics[f"min_thr_hi_ch{ch}_hz"] = float(hi.min()) if len(hi) else np.nan
            metrics[f"max_thr_hi_ch{ch}_hz"] = float(hi.max()) if len(hi) else np.nan

        if lo_col in runtime.columns:
            lo = pd.to_numeric(runtime[lo_col], errors="coerce")
            lo = lo[(lo.notna()) & (lo != 0)]
            metrics[f"n_thr_lo_samples_ch{ch}"] = int(len(lo))
            metrics[f"median_thr_lo_ch{ch}_hz"] = float(lo.median()) if len(lo) else np.nan
            metrics[f"min_thr_lo_ch{ch}_hz"] = float(lo.min()) if len(lo) else np.nan
            metrics[f"max_thr_lo_ch{ch}_hz"] = float(lo.max()) if len(lo) else np.nan

        spike_times_ch = get_spikes_in_window(
            neural,
            start_s=np.nanmin(raw_time_valid) if len(raw_time_valid) else 0,
            end_s=np.nanmax(raw_time_valid) + buffer_duration_s if len(raw_time_valid) else 0,
            ch_idx=ch,
        )

        metrics[f"n_spike_crossings_ch{ch}"] = int(len(spike_times_ch))
        metrics[f"mean_crossing_rate_ch{ch}_hz"] = (
            len(spike_times_ch) / recording_duration_s
            if np.isfinite(recording_duration_s) and recording_duration_s > 0 else np.nan
        )

    # ------------------------------------------------------------
    # Example window metrics
    # ------------------------------------------------------------
    metrics["example_window_start_s"] = example_start_s
    metrics["example_window_end_s"] = example_end_s
    metrics["example_window_duration_s"] = example_end_s - example_start_s

    return pd.DataFrame([metrics])


def print_figure3_summary(metrics_df):
    if metrics_df.empty:
        print("[WARNING] No Figure 3 metrics available.")
        return

    m = metrics_df.iloc[0]

    print("\n================ ONLINE NEURAL PROCESSING SUMMARY ================\n")

    print("Recording and buffer settings")
    print(f"  Sampling rate: {m['sample_rate_hz']:.0f} Hz")
    print(f"  Samples per buffer: {int(m['samples_per_buffer'])}")
    print(f"  Buffer duration: {m['buffer_duration_ms']:.1f} ms")
    print(f"  Raw neural buffers saved: {int(m['n_raw_buffers'])}")
    print(f"  Saved channels: {int(m['n_channels_saved'])}")

    if isinstance(m.get("selected_channels", ""), str) and m["selected_channels"]:
        print(f"  Selected hardware channels: {m['selected_channels']}")

    print("\nRaw buffer timing")
    print(f"  Valid raw timestamps: {int(m['n_valid_raw_timestamps'])} / {int(m['n_raw_timestamps'])}")
    print(f"  Invalid raw timestamps: {int(m['n_invalid_raw_timestamps'])}")

    if np.isfinite(m["raw_buffer_covered_duration_s"]):
        print(f"  Raw buffer covered duration: {m['raw_buffer_covered_duration_s']:.2f} s")
        print(f"  Expected buffers from duration: {int(m['expected_raw_buffers_from_duration'])}")
        print(f"  Buffer completeness: {m['raw_buffer_completeness_percent']:.1f}%")
        print(f"  Median buffer interval: {m['median_raw_buffer_interval_ms']:.1f} ms")
        print(f"  Median interval error: {m['median_raw_buffer_interval_error_ms']:.3f} ms")
        print(f"  Large buffer gaps: {int(m['n_large_raw_buffer_gaps'])}")
        print(f"  Maximum buffer gap: {m['max_raw_buffer_gap_s']:.3f} s")

    print("\nRuntime and feature samples")
    print(f"  Runtime samples: {int(m['n_runtime_samples'])}")
    print(f"  CALIBRATING samples: {int(m['n_runtime_samples_calibrating'])}")
    print(f"  REST samples: {int(m['n_runtime_samples_rest'])}")
    print(f"  POSITIONING samples: {int(m['n_runtime_samples_positioning'])}")
    print(f"  ACTIVE samples: {int(m['n_runtime_samples_active'])}")
    print(f"  Firing-rate samples: {int(m['n_firing_rate_samples'])}")
    print(f"  Adaptive-threshold samples: {int(m['n_adaptive_threshold_samples'])}")

    print("\nDecoder output")
    print(
        f"  Nonzero decoder samples, full session: "
        f"{int(m['n_nonzero_decoder_samples'])} / {int(m['n_decision_samples'])} "
        f"({m['pct_nonzero_decoder_samples']:.1f}%)"
    )

    print(
        f"  Nonzero decoder samples, ACTIVE only: "
        f"{int(m['n_nonzero_decoder_samples_active'])} / {int(m['n_active_runtime_samples'])} "
        f"({m['pct_nonzero_decoder_samples_active']:.1f}%)"
    )

    print(f"  Decoder state changes: {int(m['n_decoder_state_changes'])}")
    print(f"  ACTIVE negative decoder samples: {int(m['n_decoder_negative_active'])}")
    print(f"  ACTIVE zero decoder samples: {int(m['n_decoder_zero_active'])}")
    print(f"  ACTIVE positive decoder samples: {int(m['n_decoder_positive_active'])}")

    print("\nMotor events")
    print(f"  Motor steps: {int(m['n_motor_steps'])}")
    print(f"  Forward steps: {int(m['n_motor_forward_steps'])}")
    print(f"  Backward steps: {int(m['n_motor_backward_steps'])}")

    if np.isfinite(m["n_motor_steps_active"]):
        print(f"  ACTIVE motor steps: {int(m['n_motor_steps_active'])}")

    if np.isfinite(m["pct_motor_steps_toward_target"]):
        print(
            f"  Motor steps toward target: "
            f"{int(m['n_motor_steps_toward_target'])} / {int(m['n_motor_steps'])} "
            f"({m['pct_motor_steps_toward_target']:.1f}%)"
        )

    print("\nChannel-level neural features")
    n_channels = int(m["n_channels_saved"])

    selected_channels = []
    if isinstance(m.get("selected_channels", ""), str) and m["selected_channels"]:
        selected_channels = [x.strip() for x in m["selected_channels"].split(",")]

    for ch in range(n_channels):
        hw_label = selected_channels[ch] if ch < len(selected_channels) else str(ch)

        print()
        print(f"  Saved channel index {ch} | hardware channel {hw_label}:")
        print(
            f"    Threshold crossings: {int(m[f'n_spike_crossings_ch{ch}'])} "
            f"({m[f'mean_crossing_rate_ch{ch}_hz']:.2f} Hz)"
        )
        print(
            f"    EMA firing rate: median {m[f'median_ema_fr_ch{ch}_hz']:.2f} Hz, "
            f"range {m[f'min_ema_fr_ch{ch}_hz']:.2f} to "
            f"{m[f'max_ema_fr_ch{ch}_hz']:.2f} Hz"
        )
        print(
            f"    High threshold: median {m[f'median_thr_hi_ch{ch}_hz']:.2f} Hz, "
            f"range {m[f'min_thr_hi_ch{ch}_hz']:.2f} to "
            f"{m[f'max_thr_hi_ch{ch}_hz']:.2f} Hz"
        )
        print(
            f"    Low threshold: median {m[f'median_thr_lo_ch{ch}_hz']:.2f} Hz, "
            f"range {m[f'min_thr_lo_ch{ch}_hz']:.2f} to "
            f"{m[f'max_thr_lo_ch{ch}_hz']:.2f} Hz"
        )

    print("\nExample figure window")
    print(
        f"  Example raw-trace window: "
        f"{m['example_window_start_s']:.2f} to {m['example_window_end_s']:.2f} s "
        f"({m['example_window_duration_s']:.2f} s)"
    )

    print("\n=================================================================\n")

def save_figure3_metrics(metrics_df, output_dir, basename):
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / f"{basename}_analysis_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print(f"[SAVED] {metrics_path}")


def save_thesis_ready_summary(metrics_df, output_dir, basename):
    output_dir.mkdir(parents=True, exist_ok=True)

    m = metrics_df.iloc[0]

    selected_channels = str(m.get("selected_channels", ""))

    text = f"""
Neural processing summary for thesis
====================================

The BMI recording contained {int(m['n_raw_buffers'])} saved neural buffers.
With a sampling rate of {m['sample_rate_hz']:.0f} Hz and {int(m['samples_per_buffer'])} samples per buffer, each buffer represented {m['buffer_duration_ms']:.1f} ms of neural data.

The raw neural buffer log covered {m['raw_buffer_covered_duration_s']:.2f} s.
The expected number of buffers from this duration was {int(m['expected_raw_buffers_from_duration'])}, giving an estimated buffer completeness of {m['raw_buffer_completeness_percent']:.1f}%.
The median interval between raw buffer timestamps was {m['median_raw_buffer_interval_ms']:.1f} ms, with a median interval error of {m['median_raw_buffer_interval_error_ms']:.3f} ms relative to the expected buffer duration.

The runtime table contained {int(m['n_runtime_samples'])} samples, including {int(m['n_runtime_samples_active'])} ACTIVE samples.
Across the recording, {int(m['n_firing_rate_samples'])} firing-rate samples and {int(m['n_adaptive_threshold_samples'])} adaptive-threshold samples were available.

Across the full session, {int(m['n_nonzero_decoder_samples'])} out of {int(m['n_decision_samples'])} decoder samples were non-zero ({m['pct_nonzero_decoder_samples']:.1f}%).
During ACTIVE periods, {int(m['n_nonzero_decoder_samples_active'])} out of {int(m['n_active_runtime_samples'])} decoder samples were non-zero ({m['pct_nonzero_decoder_samples_active']:.1f}%).

The motor table contained {int(m['n_motor_steps'])} Arduino-reported motor steps, including {int(m['n_motor_forward_steps'])} forward steps and {int(m['n_motor_backward_steps'])} backward steps.

Selected hardware channels: {selected_channels}
""".strip()

    n_channels = int(m["n_channels_saved"])
    for ch in range(n_channels):
        text += f"""

Channel {ch}
---------
Threshold crossings: {int(m[f'n_spike_crossings_ch{ch}'])}
Mean crossing rate: {m[f'mean_crossing_rate_ch{ch}_hz']:.2f} Hz
Median EMA firing rate: {m[f'median_ema_fr_ch{ch}_hz']:.2f} Hz
EMA firing-rate range: {m[f'min_ema_fr_ch{ch}_hz']:.2f} to {m[f'max_ema_fr_ch{ch}_hz']:.2f} Hz
Median high threshold: {m[f'median_thr_hi_ch{ch}_hz']:.2f} Hz
Median low threshold: {m[f'median_thr_lo_ch{ch}_hz']:.2f} Hz
""".rstrip()

    txt_path = output_dir / f"{basename}_thesis_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[SAVED] {txt_path}")


# ============================================================
# MAIN FIGURE FUNCTION
# ============================================================
def make_figure_3(runtime_csv, motor_csv, h5_path, output_dir, basename):
    runtime = load_runtime_table(runtime_csv)
    motor = load_motor_table(motor_csv, runtime_t0=runtime["t"].iloc[0])
    neural = load_h5_neural_data(h5_path, runtime_t0=runtime["t"].iloc[0])

    example_start_s, example_end_s = choose_example_window(
        runtime=runtime,
        raw_time_s=neural["raw_time_s"],
    )

    feature_start_s = max(runtime["time_s"].min(), example_start_s - FEATURE_WINDOW_PADDING_S)
    feature_end_s = min(runtime["time_s"].max(), example_end_s + FEATURE_WINDOW_PADDING_S)

    ch = EXAMPLE_CHANNEL_INDEX

    if ch < 0 or ch >= neural["num_channels"]:
        raise ValueError(
            f"EXAMPLE_CHANNEL_INDEX={ch} is invalid. "
            f"Saved data contains {neural['num_channels']} channels."
        )

    trace_data = reconstruct_channel_trace(
        neural=neural,
        start_s=example_start_s,
        end_s=example_end_s,
        ch_idx=ch,
    )

    time_raw = trace_data["time_s"] - example_start_s
    raw_trace = trace_data["trace"]
    diff_trace = differentiate_signal(raw_trace)
    diff_threshold = trace_data["threshold"]

    spike_times = get_spikes_in_window(
        neural=neural,
        start_s=example_start_s,
        end_s=example_end_s,
        ch_idx=ch,
    )

    spike_times_plot = spike_times - example_start_s

    buffer_starts = get_buffer_starts_in_window(
        neural=neural,
        start_s=example_start_s,
        end_s=example_end_s,
    )

    metrics_df = calculate_figure3_metrics(
        runtime=runtime,
        motor=motor,
        neural=neural,
        example_start_s=example_start_s,
        example_end_s=example_end_s,
    )

    print_figure3_summary(metrics_df)
    save_figure3_metrics(metrics_df, output_dir, basename)
    save_thesis_ready_summary(metrics_df, output_dir, basename)

    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(13.4, 7.8),
        gridspec_kw={
            "height_ratios": [1.05, 1.15, 1.45, 0.95],
            "hspace": 0.34,
        },
    )

    ax_raw, ax_diff, ax_feat, ax_dec = axes

    fig.suptitle(
        "Online neural processing validation",
        x=0.13,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Raw neural trace
    # ------------------------------------------------------------
    selected_channels = neural["selected_channels"]
    ax_raw.plot(
        time_raw,
        raw_trace,
        color=COLOR_RAW,
        linewidth=0.65,
        label = f"Raw signal, channel {selected_channels[ch]}",
        zorder=4,
    )

    if RAW_YLIM is not None:
        ax_raw.set_ylim(RAW_YLIM)
    
    if SHOW_BUFFER_STARTS:
        add_buffer_start_markers(ax_raw, buffer_starts)

    ax_raw.legend(
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        borderaxespad=0,
    )

    if selected_channels is not None and ch < len(selected_channels):
        ch_label = f"channel {selected_channels[ch]}"
    else:
        ch_label = f"channel {ch}"

    ax_raw.set_ylabel(f"Raw signal\n({RAW_UNIT})")
    ax_raw.set_title(f"Example raw neural trace, {ch_label}", loc="left", fontsize=10)
    add_panel_label(ax_raw, "A")
    clean_axis(ax_raw)

    # ------------------------------------------------------------
    # B. Differentiated trace, threshold, and logged spike crossings
    # ------------------------------------------------------------
    ax_diff.plot(
        time_raw,
        diff_trace,
        color=COLOR_DIFF,
        linewidth=0.65,
        label="Differentiated signal",
        zorder=4,
    )

    if np.isfinite(diff_threshold).any():
        ax_diff.plot(
            time_raw,
            diff_threshold,
            color=COLOR_THRESHOLD,
            linewidth=1.0,
            linestyle="--",
            label="Detection threshold",
            zorder=5,
        )

    if DIFF_YLIM is not None:
        ax_diff.set_ylim(DIFF_YLIM)

    # Use logged spike crossing samples as event timing.
    # These are plotted as ticks to show event detection timing without implying
    # an exact waveform amplitude for each marker.
    if len(spike_times_plot) > 0:
        ymin, ymax = ax_diff.get_ylim()
        tick_y0 = ymin + 0.04 * (ymax - ymin)
        tick_y1 = ymin + 0.16 * (ymax - ymin)

        ax_diff.vlines(
            spike_times_plot,
            tick_y0,
            tick_y1,
            color=COLOR_SPIKES,
            linewidth=0.8,
            alpha=0.85,
            label="Logged crossing",
            zorder=6,
        )
    
    if SHOW_BUFFER_STARTS:
        add_buffer_start_markers(ax_diff, buffer_starts)

    ax_diff.set_ylabel(f"Diff. signal\n({RAW_UNIT}/sample)")
    ax_diff.set_xlabel("Time from raw-trace window start (s)")
    ax_diff.set_title("Logged threshold-crossing events", loc="left", fontsize=10)
    ax_diff.legend(
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        borderaxespad=0,
    )
    add_panel_label(ax_diff, "B")
    clean_axis(ax_diff)

    # ------------------------------------------------------------
    # Feature window data
    # ------------------------------------------------------------
    runtime_f = runtime[
        (runtime["time_s"] >= feature_start_s) &
        (runtime["time_s"] <= feature_end_s)
    ].copy()

    runtime_f["plot_time_s"] = runtime_f["time_s"] - feature_start_s

    motor_f = motor[
        (motor["time_s"] >= feature_start_s) &
        (motor["time_s"] <= feature_end_s)
    ].copy()

    motor_f["plot_time_s"] = motor_f["time_s"] - feature_start_s

    # ------------------------------------------------------------
    # C. EMA firing rates with adaptive thresholds
    # ------------------------------------------------------------
    add_state_background_runtime(
        ax_feat,
        runtime=runtime,
        start_s=feature_start_s,
        end_s=feature_end_s,
        alpha=0.18,
    )

    # EMA firing rates
    ax_feat.plot(
        runtime_f["plot_time_s"],
        runtime_f["ema_fr_ch0"],
        color=COLOR_CH0,
        linewidth=1.3,
        label=f"EMA firing rate ch{selected_channels[ch] if selected_channels is not None and ch < len(selected_channels) else ch}",
        zorder=4,
    )

    ax_feat.plot(
        runtime_f["plot_time_s"],
        runtime_f["ema_fr_ch1"],
        color=COLOR_CH1,
        linewidth=1.3,
        label=f"EMA firing rate ch{selected_channels[ch+1] if selected_channels is not None and (ch+1) < len(selected_channels) else ch+1}",
        zorder=4,
    )

    # Thresholds
    ax_feat.plot(
        runtime_f["plot_time_s"],
        runtime_f["thr_hi_ch0"],
        color=COLOR_CH0,
        linewidth=1.0,
        linestyle="--",
        alpha=0.9,
        label=f"ch{selected_channels[ch]} high threshold",
        zorder=3,
    )

    ax_feat.plot(
        runtime_f["plot_time_s"],
        runtime_f["thr_lo_ch0"],
        color=COLOR_CH0,
        linewidth=1.0,
        linestyle=":",
        alpha=0.9,
        label=f"ch{selected_channels[ch]} low threshold",
        zorder=3,
    )

    ax_feat.plot(
        runtime_f["plot_time_s"],
        runtime_f["thr_hi_ch1"],
        color=COLOR_CH1,
        linewidth=1.0,
        linestyle="--",
        alpha=0.9,
        label=f"ch{selected_channels[ch+1]} high threshold",
        zorder=3,
    )

    ax_feat.plot(
        runtime_f["plot_time_s"],
        runtime_f["thr_lo_ch1"],
        color=COLOR_CH1,
        linewidth=1.0,
        linestyle=":",
        alpha=0.9,
        label=f"ch{selected_channels[ch+1]} low threshold",
        zorder=3,
    )

    ax_feat.set_ylabel("Firing rate / threshold (Hz)")
    ax_feat.set_title("Online firing-rate features and adaptive thresholds", loc="left", fontsize=10)

    ax_feat.legend(
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        borderaxespad=0,
    )

    add_panel_label(ax_feat, "C")
    clean_axis(ax_feat)
    # ------------------------------------------------------------
    # D. Decoder output
    # ------------------------------------------------------------
    add_state_background_runtime(
        ax_dec,
        runtime=runtime,
        start_s=feature_start_s,
        end_s=feature_end_s,
        alpha=0.18,
    )

    ax_dec.axhline(0, color="0.25", linewidth=0.7)

    ax_dec.step(
        runtime_f["plot_time_s"],
        runtime_f["decision"],
        where="post",
        color=COLOR_DECODER,
        linewidth=1.1,
        label = "Decoder output",
        zorder=4,
    )

    # Arduino-reported step events within the same feature window.
    forward_steps = motor_f[pd.to_numeric(motor_f["step_dir"], errors="coerce") > 0].copy()
    backward_steps = motor_f[pd.to_numeric(motor_f["step_dir"], errors="coerce") < 0].copy()

    # Plot short event ticks near the bottom of the decoder panel.
    # These represent actuator-side step acknowledgements, not just issued commands.
    if not forward_steps.empty:
        ax_dec.vlines(
            forward_steps["plot_time_s"],
            -1.5,
            -1.2,
            color="#2ca25f",
            linewidth=1.1,
            alpha=0.9,
            label="Arduino forward step",
            zorder=6,
        )

    if not backward_steps.empty:
        ax_dec.vlines(
            backward_steps["plot_time_s"],
            -1.5,
            -1.2,
            color="#de2d26",
            linewidth=1.1,
            alpha=0.9,
            label="Arduino backward step",
            zorder=6,
        )

    ax_dec.set_ylim(-1.6, 1.6)
    ax_dec.set_yticks([-1, 0, 1])
    ax_dec.set_ylabel("Decoder\noutput")
    ax_dec.set_xlabel("Time from feature window start (s)")
    ax_dec.set_title("Decoder output aligned to neural features", loc="left", fontsize=10)
    deduplicate_legend(
        ax_dec,
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        borderaxespad=0,
    )
    add_panel_label(ax_dec, "D")
    clean_axis(ax_dec)

    # ------------------------------------------------------------
    # Mark raw-trace window inside feature panels
    # ------------------------------------------------------------
    raw_start_in_feature = example_start_s - feature_start_s
    raw_end_in_feature = example_end_s - feature_start_s

    for ax in [ax_feat, ax_dec]:
        ax.axvspan(
            raw_start_in_feature,
            raw_end_in_feature,
            color="white",
            alpha=0.25,
            linewidth=0,
            zorder=1,
        )
        ax.axvline(raw_start_in_feature, color="0.35", linestyle="--", linewidth=0.7, alpha=0.8)
        ax.axvline(raw_end_in_feature, color="0.35", linestyle="--", linewidth=0.7, alpha=0.8)

    # ------------------------------------------------------------
    # Final layout
    # ------------------------------------------------------------
    fig.subplots_adjust(
        left=0.13,
        right=0.78,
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
    make_figure_3(
        runtime_csv=RUNTIME_CSV,
        h5_path=H5_PATH,
        output_dir=OUTPUT_DIR,
        basename=FIGURE_BASENAME,
        motor_csv=MOTOR_CSV
    )