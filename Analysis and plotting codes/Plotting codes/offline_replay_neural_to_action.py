"""
Offline replay of the BMI online neural processing pipeline
==========================================================

Purpose
-------
This script replaces the previous Figure 3 script. It does NOT trust the
logged online spike crossings, EMA firing rates, adaptive thresholds, or
logged decoder output from old recordings, because those were generated with
the wrong raw-buffer reconstruction.

Instead, it:
1. loads the saved raw neural buffers from the HDF5 file,
2. reconstructs old flat buffers with the corrected layout:
       channels_by_samples
   and converts everything to canonical shape:
       n_buffers x samples_per_buffer x num_channels,
3. reruns the same online spike-detection and decoder logic offline,
4. saves corrected offline tables,
5. plots the corrected raw waveform -> differentiated trace -> spike events ->
   EMA firing-rate features -> decoder output -> Arduino action reference.

Important interpretation
------------------------
The Arduino step events were produced during the original online experiment.
For old recordings, those motor events came from the corrupted online decoder.
Therefore, in this script they are shown as the actual hardware history, not as
what the corrected offline decoder would necessarily have produced.

The corrected offline decoder output is the best estimate of what the online
neural-processing algorithm would have produced if the buffers had been
reconstructed correctly at recording time.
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
    "OFFLINE_REPLAY_RECORDING_BASENAME",
    "example_recording"
)

RUNTIME_CSV = Path(
    os.getenv(
        "OFFLINE_REPLAY_RUNTIME_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_runtime_table.csv"
    )
)

MOTOR_CSV = Path(
    os.getenv(
        "OFFLINE_REPLAY_MOTOR_CSV",
        RUNTIME_TABLE_DIR / f"{RECORDING_BASENAME}_motor_table.csv"
    )
)

H5_PATH = Path(
    os.getenv(
        "OFFLINE_REPLAY_H5_PATH",
        LA_RESULTS_PATH / f"{RECORDING_BASENAME}.h5"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "OFFLINE_REPLAY_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "offline_replay_outputs"
    )
)

FIGURE_BASENAME = os.getenv(
    "OFFLINE_REPLAY_FIGURE_BASENAME",
    "figure_3_offline_replayed_neural_to_action"
)

SAVE_DPI = 600
SHOW_FIGURE = True
SAVE_FIGURE = True

# Correct layout for old flat raw_buffers.
# This is the important correction.
RAW_BUFFER_LAYOUT = "channels_by_samples"

# Choose which saved channel index to show in raw/diff panels.
# This is the saved 2-channel index, not the hardware channel number.
EXAMPLE_CHANNEL_INDEX = 0

# Window selection.
# "manual" uses MANUAL_START_S and MANUAL_DURATION_S.
# "first_active" chooses the first ACTIVE window with neural data.
WINDOW_MODE = "manual"
MANUAL_START_S = 410.0
MANUAL_DURATION_S = 1.0
RAW_WINDOW_S = 0.5
FEATURE_WINDOW_PADDING_S = 10.0

RAW_SCALE = 1.0
RAW_UNIT = "mV"
RAW_YLIM = None
DIFF_YLIM = None

# ============================================================
# ONLINE ALGORITHM SETTINGS TO REPLAY
# These must match the recording script.
# ============================================================

THRESH_STD = 5.0
REFRACTORY_MS = 1.0
NOISE_SMOOTHING = 0.1
EMA_ALPHA = 0.25

CALIB_STEPS = 100
RECAL_WINDOW = 50
RECAL_INTERVAL = 20
DELTA_SD = 1.5

# Only these trial states performed neural processing in the online script.
NEURAL_PROCESSING_STATES = {"CALIBRATING", "CALIB", "ACTIVE"}


# ============================================================
# STYLE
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
COLOR_DIFF = "0.35"
COLOR_THRESHOLD = "#de2d26"
COLOR_SPIKES = "#de2d26"
COLOR_CH0 = "#1f77b4"
COLOR_CH1 = "#2ca25f"
COLOR_DECODER = "#54278f"
COLOR_ACTUAL_FWD = "#2ca25f"
COLOR_ACTUAL_BWD = "#de2d26"

STATE_COLORS = {
    "CALIBRATING": "#dceaf7",
    "CALIB": "#dceaf7",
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


def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def parse_h5_time_array(arr):
    return pd.to_datetime(read_str_array(arr), errors="coerce")


def h5_exists(h5, path):
    return path in h5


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


def deduplicate_legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h
    if unique:
        ax.legend(unique.values(), unique.keys(), **kwargs)


def inspect_h5_structure(h5_path):
    print("\n================ HDF5 STRUCTURE ================\n")
    with h5py.File(h5_path, "r") as h5:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"[DATASET] {name} shape={obj.shape} dtype={obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"[GROUP]   {name}")
        h5.visititems(visitor)
    print("\n================================================\n")


def differentiate_signal(trace):
    trace = np.asarray(trace, dtype=float)
    return np.diff(trace, prepend=trace[0])


# ============================================================
# LOAD TABLES
# ============================================================

def load_runtime_table(runtime_csv):
    runtime = pd.read_csv(runtime_csv)
    require_columns(runtime, ["t", "trial_state"], "runtime_table")

    runtime["t"] = pd.to_datetime(runtime["t"], errors="coerce")
    runtime = runtime.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    if runtime.empty:
        raise ValueError("runtime_table contains no valid timestamps.")

    runtime_t0 = runtime["t"].iloc[0]
    runtime["time_s"] = (runtime["t"] - runtime_t0).dt.total_seconds()
    runtime["trial_state"] = runtime["trial_state"].astype(str)

    return runtime


def load_motor_table(motor_csv, runtime_t0):
    if motor_csv is None or not Path(motor_csv).exists():
        print("[WARNING] Motor CSV not found. Continuing without motor events.")
        return pd.DataFrame(columns=["t", "time_s", "step_dir", "step_pos"])

    motor = pd.read_csv(motor_csv)
    require_columns(motor, ["t", "step_dir", "step_pos"], "motor_table")

    motor["t"] = pd.to_datetime(motor["t"], errors="coerce")
    motor = motor.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    motor["time_s"] = (motor["t"] - runtime_t0).dt.total_seconds()

    return motor


# ============================================================
# LOAD AND CORRECT RAW BUFFERS
# ============================================================

def canonicalize_raw_buffers(raw_buffers, samples_per_buffer, num_channels, raw_buffer_layout):
    """
    Convert raw buffers to canonical shape:
        n_buffers x samples_per_buffer x num_channels

    Old files usually have flat buffers:
        n_buffers x (samples_per_buffer * num_channels)

    Correct old flat layout:
        channels_by_samples
        ch0_sample0...ch0_sampleN, ch1_sample0...ch1_sampleN
    """
    raw_buffers = np.asarray(raw_buffers)
    expected_flat = samples_per_buffer * num_channels

    if raw_buffers.ndim == 3:
        if raw_buffers.shape[1] == samples_per_buffer and raw_buffers.shape[2] == num_channels:
            return raw_buffers.astype(np.float32, copy=True), "already_samples_by_channels_3d"
        if raw_buffers.shape[1] == num_channels and raw_buffers.shape[2] == samples_per_buffer:
            return np.transpose(raw_buffers, (0, 2, 1)).astype(np.float32, copy=True), "channels_by_samples_3d_converted"
        raise ValueError(
            f"Unexpected 3D raw_buffers shape: {raw_buffers.shape}. "
            f"Expected (n_buffers, {samples_per_buffer}, {num_channels})."
        )

    if raw_buffers.ndim != 2:
        raise ValueError(f"Unexpected raw_buffers ndim: {raw_buffers.ndim}. Shape: {raw_buffers.shape}")

    if raw_buffers.shape[1] != expected_flat:
        raise ValueError(
            "Unexpected flat raw_buffers shape.\n"
            f"raw_buffers.shape = {raw_buffers.shape}\n"
            f"Expected second dimension = {expected_flat}"
        )

    if raw_buffer_layout == "channels_by_samples":
        raw = raw_buffers.reshape(raw_buffers.shape[0], num_channels, samples_per_buffer)
        raw = np.transpose(raw, (0, 2, 1)).copy()
        return raw.astype(np.float32, copy=False), "flat_channels_by_samples_converted"

    if raw_buffer_layout == "samples_by_channels":
        raw = raw_buffers.reshape(raw_buffers.shape[0], samples_per_buffer, num_channels).copy()
        return raw.astype(np.float32, copy=False), "flat_samples_by_channels_converted"

    raise ValueError(f"Unknown RAW_BUFFER_LAYOUT: {raw_buffer_layout}")


def load_h5_neural_data(h5_path, runtime_t0):
    with h5py.File(h5_path, "r") as h5:
        if not h5_exists(h5, "neural/raw_buffers"):
            inspect_h5_structure(h5_path)
            raise ValueError("Required HDF5 dataset missing: /neural/raw_buffers")
        if not h5_exists(h5, "neural/raw_timestamps"):
            inspect_h5_structure(h5_path)
            raise ValueError("Required HDF5 dataset missing: /neural/raw_timestamps")

        raw_buffers_original = h5["neural/raw_buffers"][:]
        raw_timestamps = parse_h5_time_array(h5["neural/raw_timestamps"][:])

        sample_rate = float(h5["meta"].attrs.get("sample_rate", np.nan))
        samples_per_buffer = int(h5["meta"].attrs.get("samples_per_buffer", 0))
        num_channels = int(h5["meta"].attrs.get("num_channels", 0))
        selected_channels = h5["meta"].attrs.get("selected_channels", None)
        max_travel = h5["meta"].attrs.get("max_travel", np.nan)

        if selected_channels is not None:
            selected_channels = np.array(selected_channels).astype(int).tolist()

        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("Invalid sample_rate in HDF5 metadata.")
        if samples_per_buffer <= 0:
            raise ValueError("Invalid samples_per_buffer in HDF5 metadata.")
        if num_channels <= 0:
            raise ValueError("Invalid num_channels in HDF5 metadata.")

        raw_buffer_layout = h5["meta"].attrs.get("raw_buffer_layout", RAW_BUFFER_LAYOUT)
        if isinstance(raw_buffer_layout, bytes):
            raw_buffer_layout = raw_buffer_layout.decode()

    raw_buffers, raw_buffer_shape = canonicalize_raw_buffers(
        raw_buffers=raw_buffers_original,
        samples_per_buffer=samples_per_buffer,
        num_channels=num_channels,
        raw_buffer_layout=raw_buffer_layout,
    )

    raw_time_s = (raw_timestamps - runtime_t0).total_seconds().to_numpy()

    return {
        "raw_buffers": raw_buffers,
        "raw_time_s": raw_time_s,
        "raw_timestamps": raw_timestamps,
        "sample_rate": sample_rate,
        "samples_per_buffer": samples_per_buffer,
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "max_travel": max_travel,
        "raw_buffer_layout_used": raw_buffer_layout,
        "raw_buffer_shape": raw_buffer_shape,
    }


# ============================================================
# ALIGN RAW BUFFERS TO TRIAL STATES
# ============================================================

def assign_runtime_state_to_buffers(neural, runtime):
    raw_df = pd.DataFrame({
        "buffer_idx": np.arange(len(neural["raw_time_s"]), dtype=int),
        "raw_t": neural["raw_timestamps"],
        "raw_time_s": neural["raw_time_s"],
    }).dropna(subset=["raw_t"]).sort_values("raw_t")

    runtime_cols = ["t", "trial_state"]
    for optional in ["trial_counter", "motor_pos", "target_pos", "awaiting_step", "awaiting_goto"]:
        if optional in runtime.columns:
            runtime_cols.append(optional)

    rt = runtime[runtime_cols].copy().sort_values("t")

    aligned = pd.merge_asof(
        raw_df,
        rt,
        left_on="raw_t",
        right_on="t",
        direction="backward",
        tolerance=pd.Timedelta(seconds=1.0),
    )

    # If a few early buffers do not match backward, try nearest.
    missing = aligned["trial_state"].isna()
    if missing.any():
        nearest = pd.merge_asof(
            raw_df.loc[missing].sort_values("raw_t"),
            rt,
            left_on="raw_t",
            right_on="t",
            direction="nearest",
            tolerance=pd.Timedelta(seconds=1.0),
        )
        for col in nearest.columns:
            if col in aligned.columns and col not in ["buffer_idx", "raw_t", "raw_time_s"]:
                aligned.loc[missing, col] = nearest[col].to_numpy()

    aligned["trial_state"] = aligned["trial_state"].fillna("UNKNOWN").astype(str)

    return aligned.sort_values("buffer_idx").reset_index(drop=True)


# ============================================================
# OFFLINE REPLAY OF ONLINE ALGORITHM
# ============================================================

def detect_spikes_offline(trace_diff, running_std_value, sample_rate):
    std_now = float(np.std(trace_diff))

    if running_std_value == 0.0:
        running_std_value = std_now
    else:
        running_std_value = (
            (1.0 - NOISE_SMOOTHING) * running_std_value
            + NOISE_SMOOTHING * std_now
        )

    thr = -THRESH_STD * running_std_value

    crossings = np.where(
        (trace_diff[:-1] > thr) &
        (trace_diff[1:] <= thr)
    )[0]

    if crossings.size == 0:
        return np.array([], dtype=int), thr, running_std_value

    refractory = int(REFRACTORY_MS * sample_rate / 1000.0)
    valid = [int(crossings[0])]
    for c in crossings[1:]:
        c = int(c)
        if c - valid[-1] > refractory:
            valid.append(c)

    return np.array(valid, dtype=int), thr, running_std_value


def replay_online_algorithm(neural, buffer_states):
    raw_buffers = neural["raw_buffers"]
    sample_rate = neural["sample_rate"]
    samples_per_buffer = neural["samples_per_buffer"]
    num_channels = neural["num_channels"]
    buffer_duration = samples_per_buffer / sample_rate

    ema_fr = np.zeros(num_channels, dtype=float)
    thr_hi = np.zeros(num_channels, dtype=float)
    thr_lo = np.zeros(num_channels, dtype=float)
    running_std = np.zeros(num_channels, dtype=float)

    baseline_store = [[] for _ in range(num_channels)]
    rolling_buffer = [[] for _ in range(num_channels)]

    step_count = 0
    last_recal_step = 0

    rows = []
    spike_rows = []

    for _, state_row in buffer_states.iterrows():
        b = int(state_row["buffer_idx"])
        state = str(state_row["trial_state"])
        do_neural_processing = state in NEURAL_PROCESSING_STATES

        fr_raw = np.full(num_channels, np.nan, dtype=float)
        spike_threshold = np.full(num_channels, np.nan, dtype=float)
        spike_counts = np.zeros(num_channels, dtype=int)
        decision = np.nan
        votes = [np.nan] * num_channels

        if do_neural_processing:
            step_count += 1

            for ch in range(num_channels):
                trace = raw_buffers[b, :, ch]
                trace_diff = differentiate_signal(trace)
                spike_idx, thr, running_std[ch] = detect_spikes_offline(
                    trace_diff=trace_diff,
                    running_std_value=running_std[ch],
                    sample_rate=sample_rate,
                )

                spike_threshold[ch] = thr
                spike_counts[ch] = int(spike_idx.size)
                fr_raw[ch] = spike_idx.size / buffer_duration

                for s in spike_idx:
                    spike_rows.append({
                        "buffer_idx": b,
                        "channel": ch,
                        "sample_idx": int(s),
                        "global_sample": int(b * samples_per_buffer + int(s)),
                        "time_s": float(state_row["raw_time_s"] + int(s) / sample_rate),
                        "threshold": float(thr),
                    })

            if step_count == 1:
                ema_fr[:] = fr_raw
            else:
                ema_fr[:] = EMA_ALPHA * fr_raw + (1.0 - EMA_ALPHA) * ema_fr

            if state in {"CALIBRATING", "CALIB"}:
                for ch in range(num_channels):
                    baseline_store[ch].append(float(ema_fr[ch]))

                if step_count == CALIB_STEPS:
                    for ch in range(num_channels):
                        arr = np.array(baseline_store[ch], dtype=float)
                        med = np.median(arr)
                        mad = np.median(np.abs(arr - med))
                        sd = 1.4826 * mad
                        thr_hi[ch] = med + DELTA_SD * sd
                        thr_lo[ch] = med - DELTA_SD * sd
                    last_recal_step = step_count

            elif state == "ACTIVE":
                for ch in range(num_channels):
                    rolling_buffer[ch].append(float(ema_fr[ch]))
                    if len(rolling_buffer[ch]) > RECAL_WINDOW:
                        rolling_buffer[ch].pop(0)

                if (step_count - last_recal_step) >= RECAL_INTERVAL:
                    last_recal_step = step_count
                    for ch in range(num_channels):
                        buf = np.array(rolling_buffer[ch], dtype=float)
                        if buf.size > 2:
                            med = np.median(buf)
                            mad = np.median(np.abs(buf - med))
                            sd = 1.4826 * mad
                            thr_hi[ch] = med + DELTA_SD * sd
                            thr_lo[ch] = med - DELTA_SD * sd

                votes = []
                for ch in range(num_channels):
                    if ema_fr[ch] >= thr_hi[ch]:
                        votes.append(1)
                    elif ema_fr[ch] <= thr_lo[ch]:
                        votes.append(-1)
                    else:
                        votes.append(0)
                decision = float(np.mean(votes))

        row = {
            "buffer_idx": b,
            "time_s": float(state_row["raw_time_s"]),
            "t": state_row["raw_t"],
            "trial_state": state,
            "neural_processing": bool(do_neural_processing),
            "algorithm_step": int(step_count),
            "offline_decision": decision,
        }

        for col in ["trial_counter", "motor_pos", "target_pos", "awaiting_step", "awaiting_goto"]:
            if col in state_row.index:
                row[col] = state_row[col]

        for ch in range(num_channels):
            row[f"fr_raw_ch{ch}"] = fr_raw[ch]
            row[f"ema_fr_ch{ch}"] = ema_fr[ch] if do_neural_processing else np.nan
            row[f"spike_thr_ch{ch}"] = spike_threshold[ch]
            row[f"spike_count_ch{ch}"] = spike_counts[ch]
            row[f"thr_hi_ch{ch}"] = thr_hi[ch] if do_neural_processing else np.nan
            row[f"thr_lo_ch{ch}"] = thr_lo[ch] if do_neural_processing else np.nan
            row[f"vote_ch{ch}"] = votes[ch] if ch < len(votes) else np.nan

        rows.append(row)

    offline = pd.DataFrame(rows)
    spikes = pd.DataFrame(spike_rows)

    return offline, spikes


# ============================================================
# WINDOW AND TRACE EXTRACTION
# ============================================================

def choose_example_window(runtime, neural):
    if WINDOW_MODE == "manual":
        return float(MANUAL_START_S), float(MANUAL_START_S + MANUAL_DURATION_S)

    if WINDOW_MODE != "first_active":
        raise ValueError(f"Unknown WINDOW_MODE: {WINDOW_MODE}")

    raw_min = np.nanmin(neural["raw_time_s"])
    raw_max = np.nanmax(neural["raw_time_s"])

    active = runtime[
        (runtime["trial_state"] == "ACTIVE") &
        (runtime["time_s"] >= raw_min) &
        (runtime["time_s"] <= raw_max)
    ].copy()

    if active.empty:
        print("[WARNING] No ACTIVE window found. Falling back to first raw window.")
        start_s = raw_min
    else:
        start_s = float(active["time_s"].iloc[0])

    end_s = min(start_s + RAW_WINDOW_S, raw_max)
    return start_s, end_s


def reconstruct_trace_window(neural, offline, spikes, start_s, end_s, ch_idx):
    raw_buffers = neural["raw_buffers"]
    raw_time_s = neural["raw_time_s"]
    sample_rate = neural["sample_rate"]
    samples_per_buffer = neural["samples_per_buffer"]
    buffer_duration = samples_per_buffer / sample_rate

    buffer_mask = (
        (raw_time_s + buffer_duration >= start_s) &
        (raw_time_s <= end_s)
    )
    buffer_indices = np.where(buffer_mask)[0]

    if len(buffer_indices) == 0:
        raise ValueError("No raw buffers found in selected window.")

    all_time = []
    all_raw = []
    all_diff = []
    all_thr = []
    all_buf = []
    all_sample = []

    offline_by_buffer = offline.set_index("buffer_idx")

    for b in buffer_indices:
        sample_idx = np.arange(samples_per_buffer)
        sample_time = raw_time_s[b] + sample_idx / sample_rate
        keep = (sample_time >= start_s) & (sample_time <= end_s)

        raw = raw_buffers[b, :, ch_idx].astype(float) * RAW_SCALE
        diff = differentiate_signal(raw)

        thr_col = f"spike_thr_ch{ch_idx}"
        if b in offline_by_buffer.index and thr_col in offline_by_buffer.columns:
            thr_val = offline_by_buffer.loc[b, thr_col]
            thr_val = float(thr_val) * RAW_SCALE if np.isfinite(thr_val) else np.nan
        else:
            thr_val = np.nan

        all_time.append(sample_time[keep])
        all_raw.append(raw[keep])
        all_diff.append(diff[keep])
        all_thr.append(np.full(np.sum(keep), thr_val))
        all_buf.append(np.full(np.sum(keep), b, dtype=int))
        all_sample.append(sample_idx[keep])

    time_s = np.concatenate(all_time)
    raw = np.concatenate(all_raw)
    diff = np.concatenate(all_diff)
    threshold = np.concatenate(all_thr)
    buffer_idx = np.concatenate(all_buf)
    sample_idx = np.concatenate(all_sample)

    order = np.argsort(time_s)

    spike_sub = spikes[
        (spikes["channel"] == ch_idx) &
        (spikes["time_s"] >= start_s) &
        (spikes["time_s"] <= end_s)
    ].copy() if not spikes.empty else pd.DataFrame()

    return {
        "time_s": time_s[order],
        "plot_time_s": time_s[order] - start_s,
        "raw": raw[order],
        "diff": diff[order],
        "threshold": threshold[order],
        "buffer_idx": buffer_idx[order],
        "sample_idx": sample_idx[order],
        "spikes": spike_sub,
        "start_s": start_s,
        "end_s": end_s,
    }


def add_state_background(ax, runtime, start_s, end_s, alpha=0.18):
    sub = runtime[(runtime["time_s"] >= start_s) & (runtime["time_s"] <= end_s)].copy()
    if sub.empty:
        return

    change_id = (sub["trial_state"] != sub["trial_state"].shift()).cumsum()
    for _, part in sub.groupby(change_id):
        state = str(part["trial_state"].iloc[0])
        s = float(part["time_s"].iloc[0] - start_s)
        e = float(part["time_s"].iloc[-1] - start_s)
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
# SUMMARY AND SAVING
# ============================================================

def calculate_summary(neural, offline, spikes):
    rows = []
    recording_duration = np.nanmax(neural["raw_time_s"]) - np.nanmin(neural["raw_time_s"])

    for ch in range(neural["num_channels"]):
        ch_spikes = spikes[spikes["channel"] == ch] if not spikes.empty else pd.DataFrame()
        ema = pd.to_numeric(offline[f"ema_fr_ch{ch}"], errors="coerce").dropna()
        rows.append({
            "channel_index": ch,
            "hardware_channel": neural["selected_channels"][ch] if neural["selected_channels"] is not None and ch < len(neural["selected_channels"]) else ch,
            "n_spike_crossings_offline": int(len(ch_spikes)),
            "mean_crossing_rate_hz": float(len(ch_spikes) / recording_duration) if recording_duration > 0 else np.nan,
            "median_ema_fr_hz": float(ema.median()) if len(ema) else np.nan,
            "min_ema_fr_hz": float(ema.min()) if len(ema) else np.nan,
            "max_ema_fr_hz": float(ema.max()) if len(ema) else np.nan,
        })

    summary = pd.DataFrame(rows)

    print("\n================ OFFLINE REPLAY SUMMARY ================\n")
    print(f"Raw buffer layout used: {neural['raw_buffer_layout_used']}")
    print(f"Canonicalized raw buffer shape: {neural['raw_buffer_shape']}")
    print(f"Raw buffers: {neural['raw_buffers'].shape[0]}")
    print(f"Samples per buffer: {neural['samples_per_buffer']}")
    print(f"Sample rate: {neural['sample_rate']:.0f} Hz")
    print(f"Buffer duration: {1000 * neural['samples_per_buffer'] / neural['sample_rate']:.1f} ms")
    print(f"Offline processing rows: {len(offline)}")
    print(f"Offline spike crossings: {len(spikes)}")
    print(f"Nonzero offline decoder samples: {int((offline['offline_decision'].fillna(0) != 0).sum())}")
    print("\nPer-channel summary:")
    print(summary.to_string(index=False))
    print("\n========================================================\n")

    return summary


def save_outputs(output_dir, basename, offline, spikes, summary):
    output_dir.mkdir(parents=True, exist_ok=True)

    offline_path = output_dir / f"{basename}_offline_replay_table.csv"
    spikes_path = output_dir / f"{basename}_offline_spike_crossings.csv"
    summary_path = output_dir / f"{basename}_summary.csv"

    offline.to_csv(offline_path, index=False)
    spikes.to_csv(spikes_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"[SAVED] {offline_path}")
    print(f"[SAVED] {spikes_path}")
    print(f"[SAVED] {summary_path}")


# ============================================================
# FIGURE
# ============================================================

def make_figure(runtime, motor, neural, offline, spikes, output_dir, basename):
    ch = int(EXAMPLE_CHANNEL_INDEX)
    if ch < 0 or ch >= neural["num_channels"]:
        raise ValueError(f"EXAMPLE_CHANNEL_INDEX={ch} invalid for {neural['num_channels']} channels.")

    example_start_s, example_end_s = choose_example_window(runtime, neural)
    feature_start_s = max(np.nanmin(runtime["time_s"]), example_start_s - FEATURE_WINDOW_PADDING_S)
    feature_end_s = min(np.nanmax(runtime["time_s"]), example_end_s + FEATURE_WINDOW_PADDING_S)

    trace = reconstruct_trace_window(
        neural=neural,
        offline=offline,
        spikes=spikes,
        start_s=example_start_s,
        end_s=example_end_s,
        ch_idx=ch,
    )

    selected_channels = neural["selected_channels"]
    hw_ch = selected_channels[ch] if selected_channels is not None and ch < len(selected_channels) else ch

    offline_f = offline[
        (offline["time_s"] >= feature_start_s) &
        (offline["time_s"] <= feature_end_s)
    ].copy()
    offline_f["plot_time_s"] = offline_f["time_s"] - feature_start_s

    motor_f = motor[
        (motor["time_s"] >= feature_start_s) &
        (motor["time_s"] <= feature_end_s)
    ].copy() if not motor.empty else motor.copy()
    if not motor_f.empty:
        motor_f["plot_time_s"] = motor_f["time_s"] - feature_start_s

    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(11.2, 7.8),
        gridspec_kw={"height_ratios": [1.05, 1.15, 1.45, 1.0], "hspace": 0.36},
    )
    ax_raw, ax_diff, ax_feat, ax_dec = axes

    fig.suptitle(
        "Offline replay of neural processing and decoder output",
        x=0.13,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # A. Corrected raw trace
    ax_raw.plot(
        trace["plot_time_s"],
        trace["raw"],
        color=COLOR_RAW,
        linewidth=0.65,
        label=f"Corrected raw signal, channel {hw_ch}",
        zorder=4,
    )
    if RAW_YLIM is not None:
        ax_raw.set_ylim(RAW_YLIM)
    ax_raw.set_ylabel(f"Raw signal\n({RAW_UNIT})")
    ax_raw.set_title("Corrected raw waveform", loc="left", fontsize=10)
    add_panel_label(ax_raw, "A")
    clean_axis(ax_raw)
    ax_raw.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=True)

    # B. Corrected differentiated trace and offline spike crossings
    ax_diff.plot(
        trace["plot_time_s"],
        trace["diff"],
        color=COLOR_DIFF,
        linewidth=0.65,
        label="Differentiated signal",
        zorder=4,
    )
    if np.isfinite(trace["threshold"]).any():
        ax_diff.plot(
            trace["plot_time_s"],
            trace["threshold"],
            color=COLOR_THRESHOLD,
            linestyle="--",
            linewidth=1.0,
            label="Offline detection threshold",
            zorder=5,
        )
    if not trace["spikes"].empty:
        spike_plot_t = trace["spikes"]["time_s"].to_numpy() - example_start_s
        ymin, ymax = ax_diff.get_ylim()
        ax_diff.vlines(
            spike_plot_t,
            ymin + 0.04 * (ymax - ymin),
            ymin + 0.16 * (ymax - ymin),
            color=COLOR_SPIKES,
            linewidth=0.8,
            alpha=0.85,
            label="Offline crossing",
            zorder=6,
        )
    if DIFF_YLIM is not None:
        ax_diff.set_ylim(DIFF_YLIM)
    ax_diff.axhline(0, color="0.25", linewidth=0.7)
    ax_diff.set_ylabel(f"Diff. signal\n({RAW_UNIT}/sample)")
    ax_diff.set_xlabel("Time from raw-trace window start (s)")
    ax_diff.set_title("Offline threshold-crossing detection", loc="left", fontsize=10)
    add_panel_label(ax_diff, "B")
    clean_axis(ax_diff)
    deduplicate_legend(ax_diff, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=True)

    # C. Offline EMA firing rates and adaptive thresholds
    add_state_background(ax_feat, runtime, feature_start_s, feature_end_s, alpha=0.18)

    colors = [COLOR_CH0, COLOR_CH1]
    for c in range(neural["num_channels"]):
        color = colors[c % len(colors)]
        hw = selected_channels[c] if selected_channels is not None and c < len(selected_channels) else c
        ax_feat.plot(
            offline_f["plot_time_s"],
            offline_f[f"ema_fr_ch{c}"],
            color=color,
            linewidth=1.25,
            label=f"Offline EMA firing rate ch{hw}",
            zorder=4,
        )
        ax_feat.plot(
            offline_f["plot_time_s"],
            offline_f[f"thr_hi_ch{c}"],
            color=color,
            linestyle="--",
            linewidth=0.95,
            alpha=0.9,
            label=f"ch{hw} high threshold",
            zorder=3,
        )
        ax_feat.plot(
            offline_f["plot_time_s"],
            offline_f[f"thr_lo_ch{c}"],
            color=color,
            linestyle=":",
            linewidth=0.95,
            alpha=0.9,
            label=f"ch{hw} low threshold",
            zorder=3,
        )

    ax_feat.set_ylabel("Firing rate /\nthreshold (Hz)")
    ax_feat.set_title("Offline-replayed firing-rate features and adaptive thresholds", loc="left", fontsize=10)
    add_panel_label(ax_feat, "C")
    clean_axis(ax_feat)
    deduplicate_legend(ax_feat, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=True)

    # D. Offline decoder output and actual Arduino action reference
    add_state_background(ax_dec, runtime, feature_start_s, feature_end_s, alpha=0.18)
    ax_dec.axhline(0, color="0.25", linewidth=0.7)
    ax_dec.step(
        offline_f["plot_time_s"],
        offline_f["offline_decision"].fillna(0),
        where="post",
        color=COLOR_DECODER,
        linewidth=1.15,
        label="Offline decoder output",
        zorder=4,
    )

    if not motor_f.empty:
        step_dir_numeric = pd.to_numeric(motor_f["step_dir"], errors="coerce")
        if step_dir_numeric.isna().all():
            # Allow F/B labels.
            step_dir_str = motor_f["step_dir"].astype(str).str.upper()
            forward_steps = motor_f[step_dir_str.isin(["F", "FORWARD", "1"])]
            backward_steps = motor_f[step_dir_str.isin(["B", "BACKWARD", "-1"])]
        else:
            forward_steps = motor_f[step_dir_numeric > 0]
            backward_steps = motor_f[step_dir_numeric < 0]

        if not forward_steps.empty:
            ax_dec.vlines(
                forward_steps["plot_time_s"],
                -1.5,
                -1.2,
                color=COLOR_ACTUAL_FWD,
                linewidth=1.1,
                alpha=0.9,
                label="Actual Arduino forward step",
                zorder=6,
            )
        if not backward_steps.empty:
            ax_dec.vlines(
                backward_steps["plot_time_s"],
                -1.5,
                -1.2,
                color=COLOR_ACTUAL_BWD,
                linewidth=1.1,
                alpha=0.9,
                label="Actual Arduino backward step",
                zorder=6,
            )

    raw_start_in_feature = example_start_s - feature_start_s
    raw_end_in_feature = example_end_s - feature_start_s
    for ax in [ax_feat, ax_dec]:
        ax.axvspan(raw_start_in_feature, raw_end_in_feature, color="white", alpha=0.25, linewidth=0, zorder=1)
        ax.axvline(raw_start_in_feature, color="0.35", linestyle="--", linewidth=0.7, alpha=0.8)
        ax.axvline(raw_end_in_feature, color="0.35", linestyle="--", linewidth=0.7, alpha=0.8)

    ax_dec.set_ylim(-1.6, 1.6)
    ax_dec.set_yticks([-1, 0, 1])
    ax_dec.set_ylabel("Decoder\noutput")
    ax_dec.set_xlabel("Time from feature window start (s)")
    ax_dec.set_title("Offline decoder output with actual Arduino action reference", loc="left", fontsize=10)
    add_panel_label(ax_dec, "D")
    clean_axis(ax_dec)
    deduplicate_legend(ax_dec, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=True)

    fig.subplots_adjust(left=0.13, right=0.78, top=0.92, bottom=0.075, hspace=0.36)

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{basename}.png"
    pdf_path = output_dir / f"{basename}.pdf"

    if SAVE_FIGURE:
        fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"[SAVED] {png_path}")
        print(f"[SAVED] {pdf_path}")

    if SHOW_FIGURE:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    runtime = load_runtime_table(RUNTIME_CSV)
    runtime_t0 = runtime["t"].iloc[0]
    motor = load_motor_table(MOTOR_CSV, runtime_t0=runtime_t0)
    neural = load_h5_neural_data(H5_PATH, runtime_t0=runtime_t0)

    buffer_states = assign_runtime_state_to_buffers(neural, runtime)
    offline, spikes = replay_online_algorithm(neural, buffer_states)
    summary = calculate_summary(neural, offline, spikes)

    save_outputs(OUTPUT_DIR, FIGURE_BASENAME, offline, spikes, summary)
    make_figure(runtime, motor, neural, offline, spikes, OUTPUT_DIR, FIGURE_BASENAME)


if __name__ == "__main__":
    main()
