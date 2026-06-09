"""
Raw and differentiated waveform inspection with buffer-start markers

Purpose
-------
Inspect whether the oscillating / clustered waveform pattern aligns with
neural buffer boundaries.

This script plots:
- the raw neural trace in a selected time window
- the corresponding differentiated trace
- the online detection threshold
- logged threshold crossings
- neural buffer starts

Interpretation
--------------
These are threshold-crossing events from the online detector, not spike-sorted units.
Buffer-start markers show the start of each saved raw neural buffer.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib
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
    "WAVEFORM_INSPECTION_RECORDING_BASENAME",
    "example_recording"
)

H5_PATH = Path(
    os.getenv(
        "WAVEFORM_INSPECTION_H5_PATH",
        LA_RESULTS_PATH / f"{RECORDING_BASENAME}.h5"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "WAVEFORM_INSPECTION_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "waveform_inspection"
    )
)

OUTPUT_BASENAME = os.getenv(
    "WAVEFORM_INSPECTION_OUTPUT_BASENAME",
    "waveform_inspection_buffer_starts"
)

SAVE_FIGURE = True
SHOW_FIGURE = True
SAVE_DPI = 600

# Saved channel index, not hardware channel.
# If selected hardware channels are [96, 86]:
# CHANNEL_INDEX = 0 means hardware channel 96
# CHANNEL_INDEX = 1 means hardware channel 86
CHANNEL_INDEX = 0


# Time window to inspect, in seconds from the start of raw neural logging.
TRACE_START_S = 180
TRACE_DURATION_S = 30

RAW_BUFFER_LAYOUT = "samples_by_channels"  # "channels_by_samples"
# Alternative: "samples_by_channels"

PLOT_BOTH_THRESHOLDS = False
THRESHOLD_CHANNEL_INDEX = None  # None = use same as CHANNEL_INDEX

# Scaling and units
RAW_SCALE = 1.0
RAW_UNIT = "mV"

# Optional axis limits
RAW_YLIM = None
DIFF_YLIM = None

# Crossing display
SHOW_CROSSING_TICKS = True
SHOW_CROSSING_DOTS_ON_DIFF = True

# Buffer-start display
SHOW_BUFFER_STARTS = True
COLOR_BUFFER_START = "#3182bd"

# Label only every Nth buffer to avoid clutter.
LABEL_EVERY_N_BUFFER = 10


# ============================================================
# STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.titlesize": 10,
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
COLOR_CROSSING = "#de2d26"


# ============================================================
# HELPERS
# ============================================================

def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="0.85", linewidth=0.45)
    ax.grid(True, axis="x", color="0.92", linewidth=0.35)


def add_panel_label(ax, label):
    ax.text(
        0.012,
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


def differentiate_signal(trace):
    trace = np.asarray(trace, dtype=float)
    return np.diff(trace, prepend=trace[0])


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


# ============================================================
# LOAD DATA
# ============================================================

def load_h5_data(h5_path):
    with h5py.File(h5_path, "r") as h5:
        required = [
            "neural/raw_buffers",
            "neural/raw_timestamps",
            "neural/spike_crossing_sample",
            "neural/spike_crossing_channel",
        ]

        missing = [path for path in required if path not in h5]
        if missing:
            inspect_h5_structure(h5_path)
            raise ValueError(
                "Missing required datasets:\n" + "\n".join(missing)
            )

        sample_rate = float(h5["meta"].attrs["sample_rate"])
        samples_per_buffer = int(h5["meta"].attrs["samples_per_buffer"])
        num_channels = int(h5["meta"].attrs["num_channels"])
        raw_buffer_layout = h5["meta"].attrs.get("raw_buffer_layout", RAW_BUFFER_LAYOUT)
        if isinstance(raw_buffer_layout, bytes):
            raw_buffer_layout = raw_buffer_layout.decode()

        selected_channels = h5["meta"].attrs.get("selected_channels", None)
        if selected_channels is not None:
            selected_channels = np.array(selected_channels).astype(int).tolist()

        raw_buffers = h5["neural/raw_buffers"][:]
        raw_timestamps = parse_h5_time_array(h5["neural/raw_timestamps"][:])

        spike_crossing_sample = h5["neural/spike_crossing_sample"][:].astype(int)
        spike_crossing_channel = h5["neural/spike_crossing_channel"][:].astype(int)

        spike_threshold = None
        if "neural/spike_threshold" in h5:
            spike_threshold = h5["neural/spike_threshold"][:]

    expected_flat = samples_per_buffer * num_channels

    if raw_buffers.ndim == 3:
        # New recommended format:
        # n_buffers x samples x channels
        if raw_buffers.shape[1] == samples_per_buffer and raw_buffers.shape[2] == num_channels:
            raw_buffers = raw_buffers.copy()
            raw_buffer_shape = "samples_by_channels_3d"

        # Allow accidental old channel-major 3D format:
        # n_buffers x channels x samples
        elif raw_buffers.shape[1] == num_channels and raw_buffers.shape[2] == samples_per_buffer:
            raw_buffers = np.transpose(raw_buffers, (0, 2, 1)).copy()
            raw_buffer_shape = "channels_by_samples_3d_converted"

        else:
            raise ValueError(
                f"Unexpected 3D raw_buffers shape: {raw_buffers.shape}. "
                f"Expected (n_buffers, {samples_per_buffer}, {num_channels})."
            )

    elif raw_buffers.ndim == 2:
        if raw_buffers.shape[1] != expected_flat:
            raise ValueError(
                f"Unexpected raw_buffers shape: {raw_buffers.shape}. "
                f"Expected second dimension {expected_flat}."
            )

        if raw_buffer_layout == "samples_by_channels":
            raw_buffers = raw_buffers.reshape(
                raw_buffers.shape[0],
                samples_per_buffer,
                num_channels,
            ).copy()
            raw_buffer_shape = "samples_by_channels_flat_converted"

        elif raw_buffer_layout == "channels_by_samples":
            raw_buffers = raw_buffers.reshape(
                raw_buffers.shape[0],
                num_channels,
                samples_per_buffer,
            )
            raw_buffers = np.transpose(raw_buffers, (0, 2, 1)).copy()
            raw_buffer_shape = "channels_by_samples_flat_converted"

        else:
            raise ValueError(f"Unknown raw_buffer_layout: {raw_buffer_layout}")

    else:
        raise ValueError(f"Unexpected raw_buffers shape: {raw_buffers.shape}")

    raw_time_s = (raw_timestamps - raw_timestamps[0]).total_seconds().to_numpy()

    return {
        "sample_rate": sample_rate,
        "samples_per_buffer": samples_per_buffer,
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "raw_buffers": raw_buffers,
        "raw_time_s": raw_time_s,
        "raw_timestamps": raw_timestamps,
        "spike_crossing_sample": spike_crossing_sample,
        "spike_crossing_channel": spike_crossing_channel,
        "spike_threshold": spike_threshold,
        "recording_duration_s": float(np.nanmax(raw_time_s) - np.nanmin(raw_time_s)),
        "raw_buffer_layout": raw_buffer_layout,
        "raw_buffer_shape": raw_buffer_shape,   
    }


# ============================================================
# RECONSTRUCT TRACE WINDOW
# ============================================================

def reconstruct_trace_window(data, channel_index, start_s, duration_s):
    sample_rate = data["sample_rate"]
    samples_per_buffer = data["samples_per_buffer"]
    raw_buffers = data["raw_buffers"]
    raw_time_s = data["raw_time_s"]
    spike_threshold = data["spike_threshold"]

    end_s = start_s + duration_s
    buffer_duration_s = samples_per_buffer / sample_rate

    buffer_mask = (
        (raw_time_s + buffer_duration_s >= start_s) &
        (raw_time_s <= end_s)
    )

    buffer_indices = np.where(buffer_mask)[0]

    if len(buffer_indices) == 0:
        raise ValueError("No raw buffers found for selected time window.")

    all_time_s = []
    all_raw = []
    all_threshold = []
    all_buffer_idx = []
    all_sample_idx = []
    all_threshold_ch0 = []
    all_threshold_ch1 = []

    for b in buffer_indices:
        sample_idx = np.arange(samples_per_buffer)
        sample_time_s = raw_time_s[b] + sample_idx / sample_rate

        keep = (sample_time_s >= start_s) & (sample_time_s <= end_s)

        raw = raw_buffers[b, :, channel_index].astype(float) * RAW_SCALE

        if spike_threshold is not None:
            if THRESHOLD_CHANNEL_INDEX is None:
                threshold_value = spike_threshold[b, channel_index] * RAW_SCALE
            else:
                threshold_value = spike_threshold[b, THRESHOLD_CHANNEL_INDEX] * RAW_SCALE
        else:
            threshold_value = np.nan

        if spike_threshold is not None:
            threshold_ch0 = spike_threshold[b, 0] * RAW_SCALE
            threshold_ch1 = spike_threshold[b, 1] * RAW_SCALE
        else:
            threshold_ch0 = np.nan
            threshold_ch1 = np.nan

        all_time_s.append(sample_time_s[keep])
        all_raw.append(raw[keep])
        all_threshold.append(np.full(np.sum(keep), threshold_value))
        all_buffer_idx.append(np.full(np.sum(keep), b, dtype=int))
        all_sample_idx.append(sample_idx[keep])
        all_threshold_ch0.append(np.full(np.sum(keep), threshold_ch0))
        all_threshold_ch1.append(np.full(np.sum(keep), threshold_ch1))

    time_s = np.concatenate(all_time_s)
    raw = np.concatenate(all_raw)
    threshold = np.concatenate(all_threshold)
    buffer_idx = np.concatenate(all_buffer_idx)
    sample_idx = np.concatenate(all_sample_idx)
    threshold_ch0 = np.concatenate(all_threshold_ch0)
    threshold_ch1 = np.concatenate(all_threshold_ch1)

    order = np.argsort(time_s)

    time_s = time_s[order]
    raw = raw[order]
    threshold = threshold[order]
    buffer_idx = buffer_idx[order]
    sample_idx = sample_idx[order]
    threshold_ch0 = threshold_ch0[order]
    threshold_ch1 = threshold_ch1[order]

    diff = differentiate_signal(raw)

    return {
        "time_s": time_s,
        "plot_time_s": time_s - start_s,
        "raw": raw,
        "diff": diff,
        "threshold": threshold,
        "buffer_idx": buffer_idx,
        "sample_idx": sample_idx,
        "start_s": start_s,
        "end_s": end_s,
        "threshold_ch0": threshold_ch0,
        "threshold_ch1": threshold_ch1,
    }


# ============================================================
# RECONSTRUCT LOGGED CROSSINGS
# ============================================================

def get_logged_crossings_in_window(data, channel_index, start_s, end_s):
    spike_samples = data["spike_crossing_sample"]
    spike_channels = data["spike_crossing_channel"]

    keep_ch = spike_channels == channel_index
    spike_samples = spike_samples[keep_ch]

    samples_per_buffer = data["samples_per_buffer"]
    sample_rate = data["sample_rate"]
    raw_time_s = data["raw_time_s"]

    buffer_idx = spike_samples // samples_per_buffer

    # The detector logs the sample before the downward threshold crossing:
    # (trace_diff[:-1] > thr) & (trace_diff[1:] <= thr)
    # Therefore +1 approximates the actual crossing sample.
    sample_idx = (spike_samples % samples_per_buffer) + 1
    sample_idx = np.minimum(sample_idx, samples_per_buffer - 1)

    valid = (
        (buffer_idx >= 0) &
        (buffer_idx < len(raw_time_s)) &
        np.isfinite(raw_time_s[buffer_idx])
    )

    buffer_idx = buffer_idx[valid]
    sample_idx = sample_idx[valid]

    crossing_time_s = raw_time_s[buffer_idx] + sample_idx / sample_rate

    in_window = (
        (crossing_time_s >= start_s) &
        (crossing_time_s <= end_s)
    )

    return pd.DataFrame({
        "buffer_idx": buffer_idx[in_window].astype(int),
        "sample_idx": sample_idx[in_window].astype(int),
        "crossing_time_s": crossing_time_s[in_window],
        "plot_time_s": crossing_time_s[in_window] - start_s,
    })


def get_diff_values_at_crossings(trace, crossings):
    if crossings.empty:
        return np.array([])

    return np.interp(
        crossings["plot_time_s"].to_numpy(),
        trace["plot_time_s"],
        trace["diff"],
    )


# ============================================================
# BUFFER STARTS
# ============================================================

def get_buffer_starts_in_window(data, start_s, end_s):
    """
    Get raw neural buffer start times within the selected window.

    These are based on /neural/raw_timestamps and show where each saved
    raw neural buffer begins.
    """
    raw_time_s = np.asarray(data["raw_time_s"], dtype=float)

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
# METRICS
# ============================================================

def print_inspection_summary(data, trace, crossings, buffer_starts, channel_index):
    selected_channels = data["selected_channels"]

    if selected_channels is not None and channel_index < len(selected_channels):
        hardware_channel = selected_channels[channel_index]
    else:
        hardware_channel = channel_index

    buffer_duration_s = data["samples_per_buffer"] / data["sample_rate"]

    print("\n================ RAW TRACE INSPECTION SUMMARY ================\n")
    print(f"Saved channel index: {channel_index}")
    print(f"Hardware channel: {hardware_channel}")
    print(f"Sampling rate: {data['sample_rate']:.0f} Hz")
    print(f"Samples per buffer: {data['samples_per_buffer']}")
    print(f"Expected buffer duration: {buffer_duration_s * 1000:.1f} ms")
    print(f"Recording duration: {data['recording_duration_s']:.1f} s")
    print()
    print(f"Window: {trace['start_s']:.3f} to {trace['end_s']:.3f} s")
    print(f"Window duration: {trace['end_s'] - trace['start_s']:.3f} s")
    print(f"Samples plotted: {len(trace['raw'])}")
    print(f"Logged crossings in window: {len(crossings)}")
    print(f"Buffer starts in window: {len(buffer_starts)}")

    if len(buffer_starts) > 1:
        intervals = np.diff(buffer_starts["buffer_start_s"].to_numpy())
        print(f"Median observed buffer interval: {np.median(intervals) * 1000:.1f} ms")
        print(f"Min observed buffer interval: {np.min(intervals) * 1000:.1f} ms")
        print(f"Max observed buffer interval: {np.max(intervals) * 1000:.1f} ms")

    if len(crossings) > 0:
        print(
            f"Crossing rate in window: "
            f"{len(crossings) / (trace['end_s'] - trace['start_s']):.2f} Hz"
        )

    if np.isfinite(trace["threshold"]).any():
        print(
            f"Median detection threshold in window: "
            f"{np.nanmedian(trace['threshold']):.2f} {RAW_UNIT}/sample"
        )

    print("\n==============================================================\n")


# ============================================================
# PLOT
# ============================================================

def plot_raw_and_diff_trace(data, trace, crossings, buffer_starts, channel_index):
    selected_channels = data["selected_channels"]

    if selected_channels is not None and channel_index < len(selected_channels):
        hardware_channel = selected_channels[channel_index]
    else:
        hardware_channel = channel_index

    diff_crossing_values = get_diff_values_at_crossings(trace, crossings)

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12.0, 6.0),
        sharex=True,
        gridspec_kw={
            "height_ratios": [1.0, 1.0],
            "hspace": 0.20,
        },
    )

    ax_raw, ax_diff = axes

    fig.suptitle(
        f"Raw and differentiated trace inspection, channel {hardware_channel}",
        x=0.10,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # ------------------------------------------------------------
    # A. Raw trace
    # ------------------------------------------------------------
    ax_raw.plot(
        trace["plot_time_s"],
        trace["raw"],
        color=COLOR_RAW,
        linewidth=0.55,
        label="Raw signal",
        zorder=4,
    )

    if RAW_YLIM is not None:
        ax_raw.set_ylim(RAW_YLIM)

    if SHOW_CROSSING_TICKS and not crossings.empty:
        ymin, ymax = ax_raw.get_ylim()

        ax_raw.vlines(
            crossings["plot_time_s"],
            ymin + 0.04 * (ymax - ymin),
            ymin + 0.18 * (ymax - ymin),
            color=COLOR_CROSSING,
            linewidth=0.8,
            alpha=0.85,
            label="Logged crossing",
            zorder=6,
        )

    if SHOW_BUFFER_STARTS:
        add_buffer_start_markers(ax_raw, buffer_starts)

    ax_raw.set_ylabel(f"Raw signal\n({RAW_UNIT})")
    ax_raw.set_title("Raw waveform with logged threshold crossings and buffer starts", loc="left")
    add_panel_label(ax_raw, "A")
    clean_axis(ax_raw)

    ax_raw.legend(
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        borderaxespad=0,
    )

    # ------------------------------------------------------------
    # B. Differentiated trace
    # ------------------------------------------------------------
    ax_diff.plot(
        trace["plot_time_s"],
        trace["diff"],
        color=COLOR_DIFF,
        linewidth=0.55,
        label="Differentiated signal",
        zorder=4,
    )
    if PLOT_BOTH_THRESHOLDS:
        if np.isfinite(trace["threshold_ch0"]).any():
            ax_diff.plot(
                trace["plot_time_s"],
                trace["threshold_ch0"],
                color="#1f77b4",
                linestyle="--",
                linewidth=1.0,
                label="Threshold ch0",
                zorder=5,
            )

        if np.isfinite(trace["threshold_ch1"]).any():
            ax_diff.plot(
                trace["plot_time_s"],
                trace["threshold_ch1"],
                color="#2ca25f",
                linestyle="--",
                linewidth=1.0,
                label="Threshold ch1",
                zorder=5,
            )
    else:
        if np.isfinite(trace["threshold"]).any():
            ax_diff.plot(
                trace["plot_time_s"],
                trace["threshold"],
                color=COLOR_THRESHOLD,
                linestyle="--",
                linewidth=1.0,
                label="Detection threshold",
                zorder=5,
            )

    if DIFF_YLIM is not None:
        ax_diff.set_ylim(DIFF_YLIM)

    if SHOW_CROSSING_TICKS and not crossings.empty:
        ymin, ymax = ax_diff.get_ylim()

        ax_diff.vlines(
            crossings["plot_time_s"],
            ymin + 0.04 * (ymax - ymin),
            ymin + 0.18 * (ymax - ymin),
            color=COLOR_CROSSING,
            linewidth=0.8,
            alpha=0.85,
            label="Logged crossing",
            zorder=6,
        )

    if SHOW_CROSSING_DOTS_ON_DIFF and not crossings.empty:
        ax_diff.scatter(
            crossings["plot_time_s"],
            diff_crossing_values,
            s=18,
            color=COLOR_CROSSING,
            edgecolor="white",
            linewidth=0.35,
            label="Crossing value on diff trace",
            zorder=7,
        )

    if SHOW_BUFFER_STARTS:
        add_buffer_start_markers(ax_diff, buffer_starts)

    ax_diff.axhline(0, color="0.25", linewidth=0.7)

    ax_diff.set_ylabel(f"Diff. signal\n({RAW_UNIT}/sample)")
    ax_diff.set_xlabel("Time from selected window start (s)")
    ax_diff.set_title("Differentiated waveform with detection threshold and buffer starts", loc="left")
    add_panel_label(ax_diff, "B")
    clean_axis(ax_diff)

    ax_diff.legend(
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        borderaxespad=0,
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.76,
        top=0.90,
        bottom=0.10,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    png_path = OUTPUT_DIR / f"{OUTPUT_BASENAME}_ch{hardware_channel}_{TRACE_START_S:.1f}s.png"
    pdf_path = OUTPUT_DIR / f"{OUTPUT_BASENAME}_ch{hardware_channel}_{TRACE_START_S:.1f}s.pdf"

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
    data = load_h5_data(H5_PATH)

    if CHANNEL_INDEX < 0 or CHANNEL_INDEX >= data["num_channels"]:
        raise ValueError(
            f"CHANNEL_INDEX={CHANNEL_INDEX} is invalid. "
            f"Saved data contains {data['num_channels']} channels."
        )

    trace = reconstruct_trace_window(
        data=data,
        channel_index=CHANNEL_INDEX,
        start_s=TRACE_START_S,
        duration_s=TRACE_DURATION_S,
    )

    print("\n================ THRESHOLD CHECK ================\n")

    thr0 = trace["threshold_ch0"]
    thr1 = trace["threshold_ch1"]

    print(f"Threshold ch0 median: {np.nanmedian(thr0):.3f}")
    print(f"Threshold ch1 median: {np.nanmedian(thr1):.3f}")
    print(f"Threshold ch0 min/max: {np.nanmin(thr0):.3f} / {np.nanmax(thr0):.3f}")
    print(f"Threshold ch1 min/max: {np.nanmin(thr1):.3f} / {np.nanmax(thr1):.3f}")
    print(f"Median absolute difference: {np.nanmedian(np.abs(thr0 - thr1)):.6f}")
    print(f"Max absolute difference: {np.nanmax(np.abs(thr0 - thr1)):.6f}")

    print("\n=================================================\n")

    crossings = get_logged_crossings_in_window(
        data=data,
        channel_index=CHANNEL_INDEX,
        start_s=TRACE_START_S,
        end_s=TRACE_START_S + TRACE_DURATION_S,
    )

    buffer_starts = get_buffer_starts_in_window(
        data=data,
        start_s=TRACE_START_S,
        end_s=TRACE_START_S + TRACE_DURATION_S,
    )

    print_inspection_summary(
        data=data,
        trace=trace,
        crossings=crossings,
        buffer_starts=buffer_starts,
        channel_index=CHANNEL_INDEX,
    )

    plot_raw_and_diff_trace(
        data=data,
        trace=trace,
        crossings=crossings,
        buffer_starts=buffer_starts,
        channel_index=CHANNEL_INDEX,
    )


if __name__ == "__main__":
    main()