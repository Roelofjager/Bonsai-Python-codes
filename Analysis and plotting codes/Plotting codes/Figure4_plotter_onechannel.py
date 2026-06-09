"""
Figure 4: Movement-aligned neural activity PSTH

Dominant-channel-only version with offline raw-buffer reconstruction.

This script is intended for recordings where the online buffer reconstruction
was wrong. In those recordings, the saved raw buffers must first be reconstructed
as:

    channels x samples

For two channels and 4096 samples per buffer, the corrected buffer shape is:

    (2, 4096)

The script then selects only the dominant saved channel, channel 0, re-detects
threshold crossings offline from the corrected trace, and makes a movement-aligned
raster and PSTH.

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
    "figure_4_movement_aligned_psth_dominant_channel_offline_reconstructed"
)
SAVE_DPI = 700


# ============================================================
# RAW BUFFER RECONSTRUCTION SETTINGS
# ============================================================

# Dominant saved channel to analyze.
# This is the saved channel index in the HDF5 file.
DOMINANT_CHANNEL_INDEX = 1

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

# These should match your online logic as closely as possible.
THRESH_STD = 5.0
REFRACTORY_MS = 1.0
NOISE_SMOOTHING = 0.1

# Use differentiated trace, as in the online BMI code.
USE_DIFFERENTIATED_TRACE = True

# Threshold-crossing direction.
# Your online logic used negative threshold crossings on the differentiated signal.
DETECT_NEGATIVE_CROSSINGS = True

# Optional limit for debugging.
# Use None for the full recording.
MAX_BUFFERS_TO_PROCESS = None


# ============================================================
# PSTH SETTINGS
# ============================================================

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
# DEFLECTION METRIC SETTINGS
# ============================================================

BASELINE_WINDOW = (-1.0, -0.5)
PRE_MOVEMENT_WINDOW = (-0.25, 0.0)
POST_MOVEMENT_WINDOW = (0.0, 0.25)

# For peak deflection in the PSTH trace
PRE_PEAK_WINDOW = (-0.5, 0.0)
POST_PEAK_WINDOW = (0.0, 0.5)

# ============================================================
# PERMUTATION TEST SETTINGS
# ============================================================

RUN_PERMUTATION_TEST = True
N_PERMUTATIONS = 1000
RANDOM_SEED = 42
USE_CACHED_CROSSINGS = False
PERMUTATION_PROGRESS_EVERY = 100

BASELINE_WINDOW = (-1.0, -0.5)
PRE_MOVEMENT_WINDOW = (-0.25, 0.0)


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


def list_h5_datasets(h5):
    """
    Return all dataset paths in the HDF5 file.
    Useful for debugging if the raw-buffer dataset name is different.
    """
    paths = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            paths.append(name)

    h5.visititems(visitor)
    return paths


def find_raw_buffer_dataset(h5):
    """
    Find the raw-buffer dataset.

    If RAW_BUFFER_DATASET_PATH is set, that exact path is used.
    Otherwise, common candidate paths are searched.
    """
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

def compute_event_binned_rates(aligned_spikes):
    """
    Convert aligned spike times into an event x time-bin matrix.

    Each row is one movement event.
    Each column is one time bin.
    Values are crossing rates in Hz.
    """
    bin_edges = np.arange(-PRE_TIME_S, POST_TIME_S + BIN_SIZE_S, BIN_SIZE_S)
    bin_centers = bin_edges[:-1] + BIN_SIZE_S / 2

    if len(aligned_spikes) == 0:
        return bin_centers, np.empty((0, len(bin_centers)))

    rate_matrix = np.zeros((len(aligned_spikes), len(bin_centers)), dtype=float)

    for i, rel_spikes in enumerate(aligned_spikes):
        counts, _ = np.histogram(rel_spikes, bins=bin_edges)
        rate_matrix[i, :] = counts / BIN_SIZE_S

    return bin_centers, rate_matrix


def summarize_window_from_rate_matrix(bin_centers, rate_matrix, window):
    """
    For each movement event, average the crossing rate within a time window.
    Then summarize across events using the median and IQR.
    """
    if rate_matrix.shape[0] == 0:
        return np.nan, np.nan, np.nan

    start, end = window
    keep = (bin_centers >= start) & (bin_centers < end)

    if not np.any(keep):
        return np.nan, np.nan, np.nan

    event_rates = np.nanmean(rate_matrix[:, keep], axis=1)

    median_rate = float(np.nanmedian(event_rates))
    q25 = float(np.nanpercentile(event_rates, 25))
    q75 = float(np.nanpercentile(event_rates, 75))

    return median_rate, q25, q75


def compute_median_baseline_subtracted_psth(aligned_spikes):
    """
    Compute a baseline-subtracted PSTH trace.

    For each movement event:
    - calculate binned crossing rate
    - subtract that event's own baseline rate
    Then calculate the median and IQR across events.
    """
    bin_centers, rate_matrix = compute_event_binned_rates(aligned_spikes)

    if rate_matrix.shape[0] == 0:
        return bin_centers, np.full_like(bin_centers, np.nan), np.full_like(bin_centers, np.nan), np.full_like(bin_centers, np.nan)

    baseline_start, baseline_end = BASELINE_WINDOW
    baseline_keep = (bin_centers >= baseline_start) & (bin_centers < baseline_end)

    if not np.any(baseline_keep):
        raise ValueError("No bins found inside BASELINE_WINDOW.")

    event_baseline = np.nanmean(rate_matrix[:, baseline_keep], axis=1)
    baseline_subtracted = rate_matrix - event_baseline[:, None]

    median_trace = np.nanmedian(baseline_subtracted, axis=0)
    q25_trace = np.nanpercentile(baseline_subtracted, 25, axis=0)
    q75_trace = np.nanpercentile(baseline_subtracted, 75, axis=0)

    return bin_centers, median_trace, q25_trace, q75_trace


def peak_deflection_in_window(bin_centers, trace, window):
    """
    Return the largest absolute deflection within a window.
    This captures either an increase or decrease before/after movement.
    """
    start, end = window
    keep = (bin_centers >= start) & (bin_centers < end)

    if not np.any(keep):
        return np.nan

    sub = trace[keep]

    if len(sub) == 0 or np.all(~np.isfinite(sub)):
        return np.nan

    idx = np.nanargmax(np.abs(sub))
    return float(sub[idx])

def compute_psth_median(aligned_spikes):
    """
    Compute a median event-wise PSTH.

    Each movement event is first converted into a binned crossing-rate trace.
    The plotted PSTH is then the median across events for each time bin.
    """
    bin_edges = np.arange(-PRE_TIME_S, POST_TIME_S + BIN_SIZE_S, BIN_SIZE_S)
    bin_centers = bin_edges[:-1] + BIN_SIZE_S / 2

    if len(aligned_spikes) == 0:
        nan_trace = np.full(len(bin_centers), np.nan)
        return bin_centers, nan_trace, nan_trace, nan_trace

    rate_matrix = np.zeros((len(aligned_spikes), len(bin_centers)), dtype=float)

    for i, rel_spikes in enumerate(aligned_spikes):
        hist, _ = np.histogram(rel_spikes, bins=bin_edges)
        rate_matrix[i, :] = hist / BIN_SIZE_S

    median_rate = np.nanmedian(rate_matrix, axis=0)
    q25_rate = np.nanpercentile(rate_matrix, 25, axis=0)
    q75_rate = np.nanpercentile(rate_matrix, 75, axis=0)

    median_rate = moving_average(median_rate, PSTH_SMOOTH_BINS)
    q25_rate = moving_average(q25_rate, PSTH_SMOOTH_BINS)
    q75_rate = moving_average(q75_rate, PSTH_SMOOTH_BINS)

    return bin_centers, median_rate, q25_rate, q75_rate

def event_window_rate(rel_spikes, window):
    """
    Crossing rate for one event in one time window.
    """
    start, end = window
    count = np.sum((rel_spikes >= start) & (rel_spikes < end))
    return count / (end - start)


def table_style_window_deflection(aligned_spikes):
    """
    Deflection metric that matches the thesis table:
        median(pre-movement event rates) - median(baseline event rates)

    This is the value reported as:
        Deflection = Pre-movement median - Baseline median
    """
    if len(aligned_spikes) == 0:
        return np.nan

    baseline_rates = []
    pre_rates = []

    for rel_spikes in aligned_spikes:
        baseline_rates.append(event_window_rate(rel_spikes, BASELINE_WINDOW))
        pre_rates.append(event_window_rate(rel_spikes, PRE_MOVEMENT_WINDOW))

    baseline_med = float(np.nanmedian(baseline_rates))
    pre_med = float(np.nanmedian(pre_rates))

    return pre_med - baseline_med


def circular_shift_spike_times(spike_times, recording_duration_s, rng):
    """
    Circularly shift the full threshold-crossing time series.

    This preserves the temporal structure of the threshold crossings, but breaks
    the original alignment to motor events.
    """
    shift = rng.uniform(0, recording_duration_s)
    shifted = (spike_times + shift) % recording_duration_s
    return np.sort(shifted)


def permutation_test_deflection(spike_times, event_times, recording_duration_s):
    """
    Test whether the observed movement-aligned deflection is larger than expected
    under circularly shifted spike times.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    observed_aligned = collect_aligned_spikes(spike_times, event_times)
    observed = table_style_window_deflection(observed_aligned)

    null = np.zeros(N_PERMUTATIONS, dtype=float)

    print(
        f"  Running circular-shift permutation test with "
        f"{N_PERMUTATIONS} permutations..."
    )

    for i in range(N_PERMUTATIONS):
        if (i + 1) % PERMUTATION_PROGRESS_EVERY == 0 or (i + 1) == N_PERMUTATIONS:
            print(
                f"    Permutation progress: {i + 1}/{N_PERMUTATIONS} "
                f"({100 * (i + 1) / N_PERMUTATIONS:.1f}%)"
            )

        shifted_spikes = circular_shift_spike_times(
            spike_times=spike_times,
            recording_duration_s=recording_duration_s,
            rng=rng,
        )

        shifted_aligned = collect_aligned_spikes(shifted_spikes, event_times)
        null[i] = table_style_window_deflection(shifted_aligned)

    # Two-sided p-value
    p_two_sided = (np.sum(np.abs(null) >= abs(observed)) + 1) / (N_PERMUTATIONS + 1)

    # Directional p-values can also be useful
    p_greater = (np.sum(null >= observed) + 1) / (N_PERMUTATIONS + 1)
    p_less = (np.sum(null <= observed) + 1) / (N_PERMUTATIONS + 1)

    null_q025 = float(np.nanpercentile(null, 2.5))
    null_q975 = float(np.nanpercentile(null, 97.5))

    return {
        "observed_deflection_hz": observed,
        "null_mean_deflection_hz": float(np.nanmean(null)),
        "null_q025_deflection_hz": null_q025,
        "null_q975_deflection_hz": null_q975,
        "p_two_sided": float(p_two_sided),
        "p_greater": float(p_greater),
        "p_less": float(p_less),
    }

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
    Reconstruct one raw buffer into shape:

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

    # Case 1: flattened buffer.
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

    # Case 2: already 2D.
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

    # Case 3: something higher-dimensional but still one buffer.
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
# OFFLINE SPIKE DETECTION FROM CORRECTED CHANNEL 0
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
        candidate_idx = np.where(
            (signal[:-1] < -threshold) &
            (signal[1:] >= -threshold)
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


def reconstruct_and_detect_channel0_from_h5(h5_path):
    """
    Load raw buffers, reconstruct each buffer correctly as channels x samples,
    select dominant channel 0, and re-detect threshold crossings offline.
    """
    all_spike_times = []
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

        print("\n================ RAW BUFFER RECONSTRUCTION ================\n")
        print(f"HDF5 file: {h5_path}")
        print(f"Raw buffer dataset: {raw_path}")
        print(f"Raw buffer dataset shape: {raw_dataset.shape}")
        print(f"Sample rate: {sample_rate:.1f} Hz")
        print(f"Samples per buffer: {samples_per_buffer}")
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

                spike_times = buffer_start_time_s + crossing_idx / sample_rate
                global_samples = buffer_idx * samples_per_buffer + crossing_idx

                all_spike_times.extend(spike_times.tolist())
                all_global_samples.extend(global_samples.tolist())
                all_buffer_indices.extend([buffer_idx] * len(crossing_idx))
                all_sample_indices.extend(crossing_idx.tolist())

            threshold_rows.append({
                "buffer_index": buffer_idx,
                "buffer_time_s": raw_time_s[buffer_idx],
                "current_sigma": current_sigma,
                "running_sigma": running_sigma,
                "threshold": threshold,
                "n_crossings_channel0": len(crossing_idx),
            })

            n_buffers_processed += 1

    spike_time_s = np.asarray(all_spike_times, dtype=float)
    global_samples = np.asarray(all_global_samples, dtype=int)
    buffer_indices = np.asarray(all_buffer_indices, dtype=int)
    sample_indices = np.asarray(all_sample_indices, dtype=int)

    order = np.argsort(spike_time_s)
    spike_time_s = spike_time_s[order]
    global_samples = global_samples[order]
    buffer_indices = buffer_indices[order]
    sample_indices = sample_indices[order]

    threshold_df = pd.DataFrame(threshold_rows)

    recording_duration_s = float(np.nanmax(raw_time_s) - np.nanmin(raw_time_s))

    print(f"\n================ OFFLINE CHANNEL {DOMINANT_CHANNEL_INDEX} DETECTION SUMMARY ================\n")
    print(f"Detected crossings, channel {DOMINANT_CHANNEL_INDEX}: {len(spike_time_s)}")
    print(f"Recording duration: {recording_duration_s:.2f} s")

    if recording_duration_s > 0:
        print(
            f"Mean crossing rate, channel {DOMINANT_CHANNEL_INDEX}: "
            f"{len(spike_time_s) / recording_duration_s:.2f} Hz"
        )

    print(
        f"\nInterpretation note: these are offline re-detected threshold crossings "
        f"from corrected channel {DOMINANT_CHANNEL_INDEX} buffers."
    )
    print("\n====================================================================\n")

    return {
        "spike_time_s": spike_time_s,
        "global_samples": global_samples,
        "buffer_indices": buffer_indices,
        "sample_indices": sample_indices,
        "runtime_t0": runtime_t0,
        "sample_rate": sample_rate,
        "samples_per_buffer": samples_per_buffer,
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "recording_duration_s": recording_duration_s,
        "threshold_df": threshold_df,
    }


def align_motor_times_to_h5_clock(motor, runtime_t0):
    """
    Convert motor timestamps to seconds relative to the HDF5 raw timestamp clock.

    This assumes motor_table timestamps and neural raw timestamps both come from
    the same Python datetime.now() wall-clock source.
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

    spike_times_ch0 = spike_data["spike_time_s"]

    for condition, sub in motor.groupby("condition"):
        event_times = sub["event_time_s"].to_numpy()
        aligned = collect_aligned_spikes(spike_times_ch0, event_times)

        perm = {
            "observed_deflection_hz": np.nan,
            "null_mean_deflection_hz": np.nan,
            "null_q025_deflection_hz": np.nan,
            "null_q975_deflection_hz": np.nan,
            "p_two_sided": np.nan,
            "p_greater": np.nan,
            "p_less": np.nan,
        }

        if RUN_PERMUTATION_TEST:
            perm = permutation_test_deflection(
                spike_times=spike_times_ch0,
                event_times=event_times,
                recording_duration_s=spike_data["recording_duration_s"],
            )

        bin_centers, rate_matrix = compute_event_binned_rates(aligned)

        baseline_med, baseline_q25, baseline_q75 = summarize_window_from_rate_matrix(
            bin_centers,
            rate_matrix,
            BASELINE_WINDOW,
        )

        pre_med, pre_q25, pre_q75 = summarize_window_from_rate_matrix(
            bin_centers,
            rate_matrix,
            PRE_MOVEMENT_WINDOW,
        )

        post_med, post_q25, post_q75 = summarize_window_from_rate_matrix(
            bin_centers,
            rate_matrix,
            POST_MOVEMENT_WINDOW,
        )

        bs_bin_centers, median_bs_trace, q25_bs_trace, q75_bs_trace = (
            compute_median_baseline_subtracted_psth(aligned)
        )

        pre_deflection = pre_med - baseline_med
        post_deflection = post_med - baseline_med

        peak_pre_deflection = peak_deflection_in_window(
            bs_bin_centers,
            median_bs_trace,
            PRE_PEAK_WINDOW,
        )

        peak_post_deflection = peak_deflection_in_window(
            bs_bin_centers,
            median_bs_trace,
            POST_PEAK_WINDOW,
        )

        selected_channels = spike_data["selected_channels"]

        rows.append({
            "channel_index": DOMINANT_CHANNEL_INDEX,
            "hardware_channel": (
                selected_channels[DOMINANT_CHANNEL_INDEX]
                if selected_channels is not None
                else np.nan
            ),
            "condition": condition,
            "n_events": len(event_times),
            "n_spikes_total_channel": len(spike_times_ch0),
            "recording_duration_s": spike_data["recording_duration_s"],
            "mean_crossing_rate_full_recording_hz": (
                len(spike_times_ch0) / spike_data["recording_duration_s"]
                if spike_data["recording_duration_s"] > 0 else np.nan
            ),

            "baseline_window": f"{BASELINE_WINDOW[0]} to {BASELINE_WINDOW[1]} s",
            "pre_movement_window": f"{PRE_MOVEMENT_WINDOW[0]} to {PRE_MOVEMENT_WINDOW[1]} s",
            "post_movement_window": f"{POST_MOVEMENT_WINDOW[0]} to {POST_MOVEMENT_WINDOW[1]} s",

            "baseline_median_rate_hz": baseline_med,
            "baseline_q25_rate_hz": baseline_q25,
            "baseline_q75_rate_hz": baseline_q75,

            "pre_movement_median_rate_hz": pre_med,
            "pre_movement_q25_rate_hz": pre_q25,
            "pre_movement_q75_rate_hz": pre_q75,

            "post_movement_median_rate_hz": post_med,
            "post_movement_q25_rate_hz": post_q25,
            "post_movement_q75_rate_hz": post_q75,

            "pre_minus_baseline_median_hz": pre_deflection,
            "post_minus_baseline_median_hz": post_deflection,

            "peak_pre_movement_deflection_hz": peak_pre_deflection,
            "peak_post_movement_deflection_hz": peak_post_deflection,

            "perm_observed_deflection_hz": perm["observed_deflection_hz"],
            "perm_null_mean_deflection_hz": perm["null_mean_deflection_hz"],
            "perm_null_q025_deflection_hz": perm["null_q025_deflection_hz"],
            "perm_null_q975_deflection_hz": perm["null_q975_deflection_hz"],
            "perm_p_two_sided": perm["p_two_sided"],
            "perm_p_greater": perm["p_greater"],
            "perm_p_less": perm["p_less"],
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
            f"  Baseline median rate ({row['baseline_window']}): "
            f"{row['baseline_median_rate_hz']:.2f} Hz "
            f"[IQR {row['baseline_q25_rate_hz']:.2f} to "
            f"{row['baseline_q75_rate_hz']:.2f}]"
        )

        print(
            f"  Pre-movement median rate ({row['pre_movement_window']}): "
            f"{row['pre_movement_median_rate_hz']:.2f} Hz "
            f"[IQR {row['pre_movement_q25_rate_hz']:.2f} to "
            f"{row['pre_movement_q75_rate_hz']:.2f}]"
        )

        print(
            f"  Post-movement median rate ({row['post_movement_window']}): "
            f"{row['post_movement_median_rate_hz']:.2f} Hz "
            f"[IQR {row['post_movement_q25_rate_hz']:.2f} to "
            f"{row['post_movement_q75_rate_hz']:.2f}]"
        )

        print(
            f"  Pre - baseline median: "
            f"{row['pre_minus_baseline_median_hz']:.2f} Hz"
        )

        print(
            f"  Post - baseline median: "
            f"{row['post_minus_baseline_median_hz']:.2f} Hz"
        )

        # print(
        #     f"  Peak pre-movement deflection, baseline-subtracted median PSTH: "
        #     f"{row['peak_pre_movement_deflection_hz']:.2f} Hz"
        # )

        # print(
        #     f"  Peak post-movement deflection, baseline-subtracted median PSTH: "
        #     f"{row['peak_post_movement_deflection_hz']:.2f} Hz"
        # )

        print(
            f"  Permutation observed deflection: "
            f"{row['perm_observed_deflection_hz']:.2f} Hz"
        )

        if "perm_p_two_sided" in metrics_df.columns:
            print(
                f"  Circular-shift permutation p-value, two-sided: "
                f"{row['perm_p_two_sided']:.4f}"
            )
            print(
                f"  Null 95% interval: "
                f"{row['perm_null_q025_deflection_hz']:.2f} to "
                f"{row['perm_null_q975_deflection_hz']:.2f} Hz"
            )
            print(
                f"  Directional p-value, greater: "
                f"{row['perm_p_greater']:.4f}"
            )
            print(
                f"  Directional p-value, less: "
                f"{row['perm_p_less']:.4f}"
            )

        print()

    print("Interpretation note: these are offline threshold-crossing rates, not spike-sorted unit rates.")
    print("\n===============================================================\n")

def save_outputs(spike_data, metrics_df, output_dir, basename):
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / f"{basename}_analysis_metrics.csv"
    crossings_path = output_dir / f"{basename}_offline_channel0_crossings.csv"
    thresholds_path = output_dir / f"{basename}_offline_threshold_history.csv"

    metrics_df.to_csv(metrics_path, index=False)

    crossing_df = pd.DataFrame({
        "spike_time_s": spike_data["spike_time_s"],
        "global_sample": spike_data["global_samples"],
        "buffer_index": spike_data["buffer_indices"],
        "sample_index_within_buffer": spike_data["sample_indices"],
        "channel_index": DOMINANT_CHANNEL_INDEX,
    })

    selected_channels = spike_data["selected_channels"]
    if selected_channels is not None:
        crossing_df["hardware_channel"] = selected_channels[DOMINANT_CHANNEL_INDEX]

    crossing_df.to_csv(crossings_path, index=False)
    spike_data["threshold_df"].to_csv(thresholds_path, index=False)

    print(f"[SAVED] {metrics_path}")
    print(f"[SAVED] {crossings_path}")
    print(f"[SAVED] {thresholds_path}")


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

    ax.axvline(
        0,
        color=COLOR_EVENT,
        linestyle="--",
        linewidth=1.0,
        label="Movement onset",
    )

    ax.set_xlim(-PRE_TIME_S, POST_TIME_S)
    ax.set_ylim(0.5, len(aligned_plot) + 1.5)
    ax.set_ylabel("Event number")
    ax.set_title(title, loc="left", fontsize=10)
    clean_axis(ax)


def compute_psth_mean(aligned_spikes):
    """
    Compute mean PSTH in Hz across movement events.
    This is better for plotting sparse threshold-crossing data than the median PSTH.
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


def baseline_subtract_psth(bin_centers, fr):
    """
    Subtract the mean PSTH value in the baseline window.
    Baseline window is defined by BASELINE_WINDOW.
    """
    baseline_keep = (
        (bin_centers >= BASELINE_WINDOW[0]) &
        (bin_centers < BASELINE_WINDOW[1])
    )

    if not np.any(baseline_keep):
        return fr

    baseline = np.nanmean(fr[baseline_keep])
    return fr - baseline


def plot_psth(ax, condition_to_aligned, condition_to_color, title):
    plotted_any = False

    for condition, aligned in condition_to_aligned.items():
        if len(aligned) < MIN_EVENTS_PER_CONDITION:
            continue

        bin_centers, fr = compute_psth_mean(aligned)
        fr_bs = baseline_subtract_psth(bin_centers, fr)

        ax.plot(
            bin_centers,
            fr_bs,
            color=condition_to_color.get(condition, COLOR_ALL),
            linewidth=1.7,
            label=f"{condition} (n={len(aligned)})",
        )

        plotted_any = True

    if not plotted_any:
        all_aligned = []
        for aligned in condition_to_aligned.values():
            all_aligned.extend(aligned)

        bin_centers, fr = compute_psth_mean(all_aligned)
        fr_bs = baseline_subtract_psth(bin_centers, fr)

        ax.plot(
            bin_centers,
            fr_bs,
            color=COLOR_ALL,
            linewidth=1.7,
            label=f"All movements (n={len(all_aligned)})",
        )

    ax.axhline(
        0,
        color="0.35",
        linestyle="-",
        linewidth=0.8,
    )

    ax.axvline(
        0,
        color=COLOR_EVENT,
        linestyle="--",
        linewidth=1.0,
        label="Movement onset",
    )

    ax.set_xlim(-PRE_TIME_S, POST_TIME_S)
    ax.set_ylabel("Crossing rate relative to baseline (Hz)")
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
def set_shared_psth_ylim(axes, condition_to_aligned):
    """
    Set the same y-axis limits for all PSTH axes.
    Uses baseline-subtracted mean PSTHs.
    """
    all_rates = []

    for aligned in condition_to_aligned.values():
        if len(aligned) < MIN_EVENTS_PER_CONDITION:
            continue

        bin_centers, fr = compute_psth_mean(aligned)
        fr_bs = baseline_subtract_psth(bin_centers, fr)

        fr_bs = fr_bs[np.isfinite(fr_bs)]
        if len(fr_bs) > 0:
            all_rates.extend(fr_bs.tolist())

    if len(all_rates) == 0:
        return

    ymax = max(abs(float(np.min(all_rates))), abs(float(np.max(all_rates))))
    padding = 0.10 * ymax if ymax > 0 else 1.0

    for ax in axes[:, 1]:
        ax.set_ylim(-(ymax + padding), ymax + padding)


def make_figure_4(h5_path, motor_csv, output_dir, basename):
    cached_crossings_path = output_dir / f"{basename}_offline_channel0_crossings.csv"
    cached_thresholds_path = output_dir / f"{basename}_offline_threshold_history.csv"

    if USE_CACHED_CROSSINGS and cached_crossings_path.exists():
        print(f"[CACHE] Loading detected crossings from: {cached_crossings_path}")

        with h5py.File(h5_path, "r") as h5:
            sample_rate, samples_per_buffer, num_channels, selected_channels = load_h5_metadata(h5)
            raw_timestamps, runtime_t0, raw_time_s = load_raw_timestamps(h5)

        crossing_df = pd.read_csv(cached_crossings_path)

        spike_data = {
            "spike_time_s": crossing_df["spike_time_s"].to_numpy(dtype=float),
            "global_samples": crossing_df["global_sample"].to_numpy(dtype=int),
            "buffer_indices": crossing_df["buffer_index"].to_numpy(dtype=int),
            "sample_indices": crossing_df["sample_index_within_buffer"].to_numpy(dtype=int),
            "runtime_t0": runtime_t0,
            "sample_rate": sample_rate,
            "samples_per_buffer": samples_per_buffer,
            "num_channels": num_channels,
            "selected_channels": selected_channels,
            "recording_duration_s": float(np.nanmax(raw_time_s) - np.nanmin(raw_time_s)),
            "threshold_df": (
                pd.read_csv(cached_thresholds_path)
                if cached_thresholds_path.exists()
                else pd.DataFrame()
            ),
        }

    else:
        spike_data = reconstruct_and_detect_channel0_from_h5(h5_path)

    motor = load_motor_table(motor_csv)
    motor = align_motor_times_to_h5_clock(motor, spike_data["runtime_t0"])
    motor = assign_conditions(motor)

    if motor.empty:
        raise ValueError("No movement events available for PSTH after filtering.")

    metrics_df = calculate_figure4_metrics(spike_data, motor)
    print_figure4_summary(metrics_df)
    save_outputs(spike_data, metrics_df, output_dir, basename)

    condition_to_color = {
        "Forward": COLOR_FORWARD,
        "Backward": COLOR_BACKWARD,
        "All movements": COLOR_ALL,
    }

    selected_channels = spike_data["selected_channels"]
    hardware_channel = (
        selected_channels[DOMINANT_CHANNEL_INDEX]
        if selected_channels is not None
        else DOMINANT_CHANNEL_INDEX
    )

    spike_times_ch0 = spike_data["spike_time_s"]

    condition_to_aligned = {}

    for condition, sub in motor.groupby("condition"):
        event_times = sub["event_time_s"].to_numpy()
        condition_to_aligned[condition] = collect_aligned_spikes(
            spike_times_ch0,
            event_times,
        )

    # Keep a stable plotting order.
    preferred_order = ["Backward", "Forward", "All movements"]
    conditions_to_plot = [
        condition for condition in preferred_order
        if condition in condition_to_aligned
    ]

    # Add any unexpected conditions at the end.
    for condition in condition_to_aligned.keys():
        if condition not in conditions_to_plot:
            conditions_to_plot.append(condition)

    if len(conditions_to_plot) == 0:
        raise ValueError("No conditions available for plotting.")

    n_conditions = len(conditions_to_plot)

    fig, axes = plt.subplots(
        nrows=n_conditions,
        ncols=2,
        figsize=(12.5, 7.4),
        gridspec_kw={
            "wspace": 0.34,
            "hspace": 0.42,
        },
    )

    # If only one condition exists, make axes consistently 2D.
    if n_conditions == 1:
        axes = np.array([axes])

    fig.suptitle(
        "Movement-aligned neural activity, offline reconstructed dominant channel",
        x=0.13,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    panel_labels = ["A", "B", "C", "D", "E", "F"]

    label_i = 0

    for row_i, condition in enumerate(conditions_to_plot):
        ax_raster = axes[row_i, 0]
        ax_psth = axes[row_i, 1]

        if label_i < len(panel_labels):
            add_panel_label(ax_raster, panel_labels[label_i])
            label_i += 1

        if label_i < len(panel_labels):
            add_panel_label(ax_psth, panel_labels[label_i])
            label_i += 1

        aligned = condition_to_aligned[condition]
        color = condition_to_color.get(condition, COLOR_ALL)

        plot_raster(
            ax=ax_raster,
            aligned_spikes=aligned,
            color=color,
            title=(
                f"Raster, {condition.lower()}, "
                f"saved channel {DOMINANT_CHANNEL_INDEX} / hardware {hardware_channel}"
            ),
        )

        # For the PSTH in this row, only plot the matching condition.
        plot_psth(
            ax=ax_psth,
            condition_to_aligned={condition: aligned},
            condition_to_color=condition_to_color,
            title=(
                f"PSTH, {condition.lower()}, "
                f"saved channel {DOMINANT_CHANNEL_INDEX} / hardware {hardware_channel}"
            ),
        )

        ax_raster.set_xlabel("Time from movement onset (s)")
        ax_psth.set_xlabel("Time from movement onset (s)")

    set_shared_psth_ylim(axes, condition_to_aligned)

    fig.subplots_adjust(
        left=0.09,
        right=0.83,
        top=0.90,
        bottom=0.10,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / f"{basename}_split_rasters.png"
    pdf_path = output_dir / f"{basename}_split_rasters.pdf"

    fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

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