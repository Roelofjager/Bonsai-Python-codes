"""
Alternative Figure 4: Early vs late movement-aligned threshold-crossing distributions

Corrected version with offline raw-buffer reconstruction.

This script is intended for recordings where the online buffer reconstruction
was wrong. It first reconstructs the saved raw buffers correctly as:

    channels x samples

For two channels and 4096 samples per buffer, this means:

    (2, 4096)

It then selects only the dominant saved channel, channel 0, re-detects
threshold crossings offline from the corrected trace, and compares the timing
of threshold crossings around early and late movement events.

Purpose:
- Correct the buffer reconstruction before any neural analysis.
- Use only the dominant saved channel, channel 0.
- Evaluate whether threshold-crossing timing around movement changes over the
  course of the experiment.
- Show early and late movement-aligned raster points.
- Summarize those points with a Gaussian kernel density estimate.

Important interpretation:
This figure validates temporal alignment and temporal stability/change over the
recording. It does not prove causal movement encoding and does not use sorted spikes.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt


# ============================================================
# USER SETTINGS
# ============================================================

MOTOR_CSV = Path(
    r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\runtime_tables\recording_data_260512_N1_BMI_Block1V2_motor_table.csv"
)

H5_PATH = Path(
    r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_260512_N1_BMI_Block1V2.h5"
)

OUTPUT_DIR = Path(
    r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\runtime_tables\Figure4b_outputs"
)

FIGURE_BASENAME = "figure_4_alternative_early_late_kde_dominant_channel_offline_reconstructed"

SAVE_DPI = 600


# ============================================================
# RAW BUFFER RECONSTRUCTION SETTINGS
# ============================================================

# Dominant saved channel to analyze.
# This is the saved channel index in the HDF5 file, not necessarily the hardware channel.
DOMINANT_CHANNEL_INDEX = 0

# Correct interpretation of old saved flattened buffers:
#
# [ch0 sample 0, ch0 sample 1, ..., ch0 sample 4095,
#  ch1 sample 0, ch1 sample 1, ..., ch1 sample 4095]
#
# Therefore:
# flat_buffer.reshape(num_channels, samples_per_buffer)
BUFFER_LAYOUT = "channels_by_samples"

# If you know the exact raw-buffer dataset path, fill it in here.
# If set to None, the script searches common paths automatically.
RAW_BUFFER_DATASET_PATH = None

RAW_BUFFER_CANDIDATES = [
    "neural/raw_buffers",
    "neural/raw_buffer",
    "neural/raw_data",
    "neural/raw",
    "raw_buffers",
    "raw_buffer",
    "raw_data",
    "buffers",
]

RAW_TIMESTAMP_DATASET_PATH = "neural/raw_timestamps"


# ============================================================
# OFFLINE SPIKE DETECTION SETTINGS
# ============================================================

# These should match your online detection logic as closely as possible.
THRESH_STD = 5.0
REFRACTORY_MS = 1.0
NOISE_SMOOTHING = 0.1

# The online BMI code used the differentiated signal.
USE_DIFFERENTIATED_TRACE = True

# The online BMI code used negative threshold crossings.
DETECT_NEGATIVE_CROSSINGS = True

# Optional limit for debugging.
# Use None for the full recording.
MAX_BUFFERS_TO_PROCESS = None


# ============================================================
# ALIGNMENT AND KDE SETTINGS
# ============================================================

PRE_TIME_S = 1.0
POST_TIME_S = 1.0

# Use only ACTIVE movement events.
ACTIVE_ONLY = True

# Early and late event fractions.
EARLY_FRACTION = 0.25
LATE_FRACTION = 0.25

# Raster settings.
MAX_RASTER_EVENTS_PER_EPOCH = 60

# KDE settings.
KDE_BANDWIDTH_S = 0.04
KDE_GRID_POINTS = 500

# Optional buffer guide lines.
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


def list_h5_datasets(h5):
    paths = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            paths.append(name)

    h5.visititems(visitor)
    return paths


def find_raw_buffer_dataset(h5):
    if RAW_BUFFER_DATASET_PATH is not None:
        if RAW_BUFFER_DATASET_PATH not in h5:
            raise ValueError(
                f"RAW_BUFFER_DATASET_PATH was set to '{RAW_BUFFER_DATASET_PATH}', "
                f"but this path does not exist in the HDF5 file."
            )
        return RAW_BUFFER_DATASET_PATH

    for path in RAW_BUFFER_CANDIDATES:
        if path in h5:
            return path

    available = list_h5_datasets(h5)
    available_text = "\n".join(available)

    raise ValueError(
        "Could not automatically find the raw-buffer dataset.\n\n"
        "Set RAW_BUFFER_DATASET_PATH manually near the top of the script.\n\n"
        "Available HDF5 datasets:\n"
        f"{available_text}"
    )


# ============================================================
# MOTOR DATA LOADING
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


def align_motor_times_to_h5_clock(motor, runtime_t0):
    motor = motor.copy()
    motor["event_time_s"] = (motor["t"] - runtime_t0).dt.total_seconds()
    motor = motor.dropna(subset=["event_time_s"])
    return motor


# ============================================================
# HDF5 METADATA AND RAW BUFFER LOADING
# ============================================================

def load_h5_metadata(h5):
    sample_rate = float(h5["meta"].attrs["sample_rate"])
    samples_per_buffer = int(h5["meta"].attrs["samples_per_buffer"])
    num_channels = int(h5["meta"].attrs["num_channels"])

    selected_channels = h5["meta"].attrs.get("selected_channels", None)
    if selected_channels is not None:
        selected_channels = np.array(selected_channels).astype(int).tolist()

    return sample_rate, samples_per_buffer, num_channels, selected_channels


def load_raw_timestamps(h5):
    if RAW_TIMESTAMP_DATASET_PATH not in h5:
        raise ValueError(
            f"Missing raw timestamp dataset: {RAW_TIMESTAMP_DATASET_PATH}"
        )

    raw_timestamps = parse_h5_time_array(h5[RAW_TIMESTAMP_DATASET_PATH][:])

    if len(raw_timestamps) == 0:
        raise ValueError("No raw timestamps available in HDF5 file.")

    runtime_t0 = raw_timestamps.iloc[0] if hasattr(raw_timestamps, "iloc") else raw_timestamps[0]
    raw_time_s = (raw_timestamps - runtime_t0).total_seconds().to_numpy()

    return raw_timestamps, runtime_t0, raw_time_s


def reconstruct_buffer_channels_by_samples(raw_buffer, num_channels, samples_per_buffer):
    """
    Reconstruct one raw buffer into:

        num_channels x samples_per_buffer

    Correct output shape:
        (num_channels, samples_per_buffer)

    For the old recordings, flattened buffers are assumed to be stored as:

        ch0 all samples, ch1 all samples, ...

    Therefore the correct reconstruction is:

        flat_buffer.reshape(num_channels, samples_per_buffer)

    not:

        flat_buffer.reshape(samples_per_buffer, num_channels).T
    """
    arr = np.asarray(raw_buffer)
    arr = np.squeeze(arr)

    expected_size = num_channels * samples_per_buffer

    if arr.ndim == 1:
        if arr.size != expected_size:
            raise ValueError(
                f"Unexpected flattened buffer size: {arr.size}. "
                f"Expected {expected_size} = {num_channels} channels x "
                f"{samples_per_buffer} samples."
            )

        if BUFFER_LAYOUT == "channels_by_samples":
            return arr.reshape(num_channels, samples_per_buffer)

        raise ValueError(f"Unknown BUFFER_LAYOUT: {BUFFER_LAYOUT}")

    if arr.ndim == 2:
        if arr.shape == (num_channels, samples_per_buffer):
            return arr

        if arr.shape == (samples_per_buffer, num_channels):
            return arr.T

        if arr.size == expected_size:
            flat = arr.reshape(-1)
            return flat.reshape(num_channels, samples_per_buffer)

        raise ValueError(
            f"Unexpected 2D buffer shape: {arr.shape}. "
            f"Expected ({num_channels}, {samples_per_buffer}) or "
            f"({samples_per_buffer}, {num_channels})."
        )

    if arr.size == expected_size:
        flat = arr.reshape(-1)
        return flat.reshape(num_channels, samples_per_buffer)

    raise ValueError(
        f"Cannot reconstruct buffer with shape {arr.shape} and size {arr.size}."
    )


def iter_raw_buffers(raw_dataset, n_timestamps, num_channels, samples_per_buffer):
    """
    Yield one raw buffer at a time.

    Supports common HDF5 layouts:
    1. raw_dataset shape = (n_buffers, num_channels * samples_per_buffer)
    2. raw_dataset shape = (n_buffers, num_channels, samples_per_buffer)
    3. raw_dataset shape = (n_buffers, samples_per_buffer, num_channels)
    4. raw_dataset shape = (n_buffers * num_channels * samples_per_buffer,)
    """
    expected_size = num_channels * samples_per_buffer

    if raw_dataset.ndim == 1:
        total_size = raw_dataset.shape[0]

        if total_size % expected_size != 0:
            raise ValueError(
                f"Raw dataset is 1D with size {total_size}, which is not divisible "
                f"by expected buffer size {expected_size}."
            )

        n_buffers = total_size // expected_size
        n_buffers = min(n_buffers, n_timestamps)

        if MAX_BUFFERS_TO_PROCESS is not None:
            n_buffers = min(n_buffers, int(MAX_BUFFERS_TO_PROCESS))

        for i in range(n_buffers):
            start = i * expected_size
            end = start + expected_size
            yield i, raw_dataset[start:end]

        return

    n_buffers = min(raw_dataset.shape[0], n_timestamps)

    if MAX_BUFFERS_TO_PROCESS is not None:
        n_buffers = min(n_buffers, int(MAX_BUFFERS_TO_PROCESS))

    for i in range(n_buffers):
        yield i, raw_dataset[i]


# ============================================================
# OFFLINE THRESHOLD-CROSSING DETECTION
# ============================================================

def detect_threshold_crossings(trace, sample_rate, running_sigma):
    """
    Detect negative threshold crossings on the differentiated trace.

    This follows the online logic conceptually:
    - differentiate the raw trace
    - update a running noise estimate
    - detect negative crossings below -THRESH_STD * running_sigma
    - enforce a refractory period
    """
    trace = np.asarray(trace, dtype=float)

    if USE_DIFFERENTIATED_TRACE:
        signal = np.diff(trace, prepend=trace[0])
    else:
        signal = trace

    current_sigma = float(np.std(signal))

    if not np.isfinite(current_sigma) or current_sigma <= 0:
        current_sigma = 1e-12

    if running_sigma is None or not np.isfinite(running_sigma) or running_sigma <= 0:
        running_sigma = current_sigma
    else:
        running_sigma = (
            (1.0 - NOISE_SMOOTHING) * running_sigma
            + NOISE_SMOOTHING * current_sigma
        )

    threshold = -THRESH_STD * running_sigma

    if DETECT_NEGATIVE_CROSSINGS:
        candidate_idx = np.where(
            (signal[:-1] > threshold) &
            (signal[1:] <= threshold)
        )[0] + 1
    else:
        positive_threshold = -threshold
        candidate_idx = np.where(
            (signal[:-1] < positive_threshold) &
            (signal[1:] >= positive_threshold)
        )[0] + 1

    refractory_samples = int(round((REFRACTORY_MS / 1000.0) * sample_rate))
    refractory_samples = max(refractory_samples, 1)

    accepted = []
    last_idx = -refractory_samples - 1

    for idx in candidate_idx:
        if idx - last_idx >= refractory_samples:
            accepted.append(idx)
            last_idx = idx

    return np.asarray(accepted, dtype=int), running_sigma, threshold, current_sigma


def reconstruct_and_detect_dominant_channel_from_h5(h5_path):
    """
    Load raw buffers, reconstruct each buffer correctly as channels x samples,
    select dominant channel 0, and re-detect threshold crossings offline.
    """
    all_crossing_times = []
    all_global_samples = []
    all_buffer_indices = []
    all_sample_indices = []

    threshold_rows = []

    with h5py.File(h5_path, "r") as h5:
        sample_rate, samples_per_buffer, num_channels, selected_channels = load_h5_metadata(h5)
        raw_timestamps, runtime_t0, raw_time_s = load_raw_timestamps(h5)

        if DOMINANT_CHANNEL_INDEX < 0 or DOMINANT_CHANNEL_INDEX >= num_channels:
            raise ValueError(
                f"DOMINANT_CHANNEL_INDEX={DOMINANT_CHANNEL_INDEX}, but HDF5 contains "
                f"{num_channels} saved channels."
            )

        raw_path = find_raw_buffer_dataset(h5)
        raw_dataset = h5[raw_path]

        buffer_duration_s = samples_per_buffer / sample_rate

        print("\n================ RAW BUFFER RECONSTRUCTION ================\n")
        print(f"HDF5 file: {h5_path}")
        print(f"Raw buffer dataset: {raw_path}")
        print(f"Raw buffer dataset shape: {raw_dataset.shape}")
        print(f"Sample rate: {sample_rate:.1f} Hz")
        print(f"Samples per buffer: {samples_per_buffer}")
        print(f"Buffer duration: {buffer_duration_s:.4f} s")
        print(f"Saved channels: {num_channels}")
        print(f"Dominant saved channel index: {DOMINANT_CHANNEL_INDEX}")

        if selected_channels is not None:
            print(f"Selected hardware channels: {selected_channels}")
            print(
                f"Dominant hardware channel: "
                f"{selected_channels[DOMINANT_CHANNEL_INDEX]}"
            )

        print(
            "\nCorrect reconstruction used per buffer: "
            "flat_buffer.reshape(num_channels, samples_per_buffer)"
        )
        print("Output buffer shape per buffer: channels x samples")
        print("\n===========================================================\n")

        running_sigma = None
        n_buffers_processed = 0

        for buffer_idx, raw_buffer in iter_raw_buffers(
            raw_dataset=raw_dataset,
            n_timestamps=len(raw_time_s),
            num_channels=num_channels,
            samples_per_buffer=samples_per_buffer,
        ):
            buffer_2d = reconstruct_buffer_channels_by_samples(
                raw_buffer=raw_buffer,
                num_channels=num_channels,
                samples_per_buffer=samples_per_buffer,
            )

            trace_ch0 = buffer_2d[DOMINANT_CHANNEL_INDEX, :]

            crossing_idx, running_sigma, threshold, current_sigma = detect_threshold_crossings(
                trace=trace_ch0,
                sample_rate=sample_rate,
                running_sigma=running_sigma,
            )

            if len(crossing_idx) > 0:
                buffer_start_time_s = raw_time_s[buffer_idx]

                crossing_times = buffer_start_time_s + crossing_idx / sample_rate
                global_samples = buffer_idx * samples_per_buffer + crossing_idx

                all_crossing_times.extend(crossing_times.tolist())
                all_global_samples.extend(global_samples.tolist())
                all_buffer_indices.extend([buffer_idx] * len(crossing_idx))
                all_sample_indices.extend(crossing_idx.tolist())

            threshold_rows.append({
                "buffer_index": buffer_idx,
                "buffer_time_s": raw_time_s[buffer_idx],
                "current_sigma": current_sigma,
                "running_sigma": running_sigma,
                "threshold": threshold,
                "n_crossings_dominant_channel": len(crossing_idx),
            })

            n_buffers_processed += 1

    crossing_time_s = np.asarray(all_crossing_times, dtype=float)
    global_samples = np.asarray(all_global_samples, dtype=int)
    buffer_indices = np.asarray(all_buffer_indices, dtype=int)
    sample_indices = np.asarray(all_sample_indices, dtype=int)

    order = np.argsort(crossing_time_s)
    crossing_time_s = crossing_time_s[order]
    global_samples = global_samples[order]
    buffer_indices = buffer_indices[order]
    sample_indices = sample_indices[order]

    threshold_df = pd.DataFrame(threshold_rows)

    recording_duration_s = float(np.nanmax(raw_time_s) - np.nanmin(raw_time_s))

    print("\n================ OFFLINE DOMINANT-CHANNEL DETECTION SUMMARY ================\n")
    print(f"Buffers processed: {n_buffers_processed}")
    print(f"Detected crossings, dominant channel: {len(crossing_time_s)}")
    print(f"Recording duration: {recording_duration_s:.2f} s")

    if recording_duration_s > 0:
        print(
            f"Mean crossing rate, dominant channel: "
            f"{len(crossing_time_s) / recording_duration_s:.2f} Hz"
        )

    print(
        "\nInterpretation note: these are offline re-detected threshold crossings "
        "from correctly reconstructed dominant-channel buffers."
    )
    print("\n==========================================================================\n")

    return {
        "crossing_time_s": crossing_time_s,
        "global_samples": global_samples,
        "buffer_indices": buffer_indices,
        "sample_indices": sample_indices,
        "runtime_t0": runtime_t0,
        "sample_rate": sample_rate,
        "samples_per_buffer": samples_per_buffer,
        "buffer_duration_s": buffer_duration_s,
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "recording_duration_s": recording_duration_s,
        "threshold_df": threshold_df,
    }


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


def collect_aligned_crossings(crossing_times, event_times):
    """
    For each event, collect threshold-crossing times relative to movement onset.
    """
    aligned = []

    for event_t in event_times:
        start = event_t - PRE_TIME_S
        end = event_t + POST_TIME_S

        rel = crossing_times[
            (crossing_times >= start) &
            (crossing_times <= end)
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

def calculate_alternative_figure4_metrics(crossing_data, early_motor, late_motor):
    rows = []

    selected_channels = crossing_data["selected_channels"]

    hw = (
        selected_channels[DOMINANT_CHANNEL_INDEX]
        if selected_channels is not None
        else np.nan
    )

    crossing_times = crossing_data["crossing_time_s"]

    for epoch, motor_epoch in [("Early", early_motor), ("Late", late_motor)]:
        event_times = motor_epoch["event_time_s"].to_numpy()
        aligned = collect_aligned_crossings(crossing_times, event_times)

        grid, points, density, peak_time, peak_density = compute_epoch_kde(aligned)
        baseline, post, delta = baseline_post_rates(aligned)

        rows.append({
            "channel_index": DOMINANT_CHANNEL_INDEX,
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
                len(crossing_times) / crossing_data["recording_duration_s"]
                if crossing_data["recording_duration_s"] > 0 else np.nan
            ),
        })

    metrics = pd.DataFrame(rows)

    diff_rows = []

    early = metrics[metrics["epoch"] == "Early"]
    late = metrics[metrics["epoch"] == "Late"]

    if not early.empty and not late.empty:
        early = early.iloc[0]
        late = late.iloc[0]

        diff_rows.append({
            "channel_index": DOMINANT_CHANNEL_INDEX,
            "hardware_channel": early["hardware_channel"],
            "early_peak_time_s": early["kde_peak_time_s"],
            "late_peak_time_s": late["kde_peak_time_s"],
            "late_minus_early_peak_time_s": (
                late["kde_peak_time_s"] - early["kde_peak_time_s"]
            ),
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

        print(
            f"Dominant saved channel {int(row['channel_index'])} "
            f"({hw_text}), {row['epoch']}:"
        )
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

            print(f"  Dominant saved channel {int(row['channel_index'])} ({hw_text}):")
            print(
                f"    KDE peak shift, late - early: "
                f"{row['late_minus_early_peak_time_s']:.3f} s"
            )
            print(
                f"    Post-baseline change, late - early: "
                f"{row['late_minus_early_post_minus_baseline_hz']:.2f} Hz"
            )

    print()
    print(
        "Interpretation note: these are offline threshold-crossing distributions "
        "from correctly reconstructed buffers, not spike-sorted unit PSTHs."
    )
    print("\n=======================================================================\n")


def save_alternative_figure4_outputs(crossing_data, metrics, diff_metrics, output_dir, basename):
    output_dir.mkdir(parents=True, exist_ok=True)

    path1 = output_dir / f"{basename}_epoch_metrics.csv"
    path2 = output_dir / f"{basename}_early_late_difference_metrics.csv"
    path3 = output_dir / f"{basename}_offline_dominant_channel_crossings.csv"
    path4 = output_dir / f"{basename}_offline_threshold_history.csv"

    metrics.to_csv(path1, index=False)
    diff_metrics.to_csv(path2, index=False)

    crossing_df = pd.DataFrame({
        "crossing_time_s": crossing_data["crossing_time_s"],
        "global_sample": crossing_data["global_samples"],
        "buffer_index": crossing_data["buffer_indices"],
        "sample_index_within_buffer": crossing_data["sample_indices"],
        "channel_index": DOMINANT_CHANNEL_INDEX,
    })

    selected_channels = crossing_data["selected_channels"]
    if selected_channels is not None:
        crossing_df["hardware_channel"] = selected_channels[DOMINANT_CHANNEL_INDEX]

    crossing_df.to_csv(path3, index=False)
    crossing_data["threshold_df"].to_csv(path4, index=False)

    print(f"[SAVED] {path1}")
    print(f"[SAVED] {path2}")
    print(f"[SAVED] {path3}")
    print(f"[SAVED] {path4}")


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

    ax.axvline(
        0,
        color=COLOR_EVENT,
        linestyle="--",
        linewidth=1.0,
        label="Movement onset",
    )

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
    crossing_data = reconstruct_and_detect_dominant_channel_from_h5(h5_path)

    motor = load_motor_table(motor_csv)
    motor = align_motor_times_to_h5_clock(motor, crossing_data["runtime_t0"])

    if motor.empty:
        raise ValueError("No movement events available after filtering.")

    early_motor, late_motor = split_early_late_events(
        motor,
        early_fraction=EARLY_FRACTION,
        late_fraction=LATE_FRACTION,
    )

    metrics, diff_metrics = calculate_alternative_figure4_metrics(
        crossing_data=crossing_data,
        early_motor=early_motor,
        late_motor=late_motor,
    )

    print_alternative_figure4_summary(metrics, diff_metrics)

    save_alternative_figure4_outputs(
        crossing_data=crossing_data,
        metrics=metrics,
        diff_metrics=diff_metrics,
        output_dir=output_dir,
        basename=basename,
    )

    selected_channels = crossing_data["selected_channels"]
    hardware_channel = (
        selected_channels[DOMINANT_CHANNEL_INDEX]
        if selected_channels is not None
        else DOMINANT_CHANNEL_INDEX
    )

    crossing_times = crossing_data["crossing_time_s"]

    early_aligned = collect_aligned_crossings(
        crossing_times,
        early_motor["event_time_s"].to_numpy(),
    )

    late_aligned = collect_aligned_crossings(
        crossing_times,
        late_motor["event_time_s"].to_numpy(),
    )

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(11.2, 3.8),
        gridspec_kw={
            "wspace": 0.36,
        },
    )

    ax_raster, ax_kde = axes

    fig.suptitle(
        "Early versus late movement-aligned threshold-crossing distributions, dominant channel",
        x=0.10,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    add_panel_label(ax_raster, "A")
    add_panel_label(ax_kde, "B")

    channel_title = (
        f"saved channel {DOMINANT_CHANNEL_INDEX} / hardware {hardware_channel}"
    )

    plot_early_late_raster(
        ax=ax_raster,
        early_aligned=early_aligned,
        late_aligned=late_aligned,
        title=f"Raster, {channel_title}",
        buffer_duration_s=crossing_data["buffer_duration_s"],
    )

    plot_early_late_kde(
        ax=ax_kde,
        early_aligned=early_aligned,
        late_aligned=late_aligned,
        title=f"Crossing-time KDE, {channel_title}",
        buffer_duration_s=crossing_data["buffer_duration_s"],
    )

    ax_raster.set_xlabel("Time from movement onset (s)")
    ax_kde.set_xlabel("Time from movement onset (s)")

    fig.subplots_adjust(
        left=0.10,
        right=0.79,
        top=0.84,
        bottom=0.18,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / f"{basename}.png"
    pdf_path = output_dir / f"{basename}.pdf"

    fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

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