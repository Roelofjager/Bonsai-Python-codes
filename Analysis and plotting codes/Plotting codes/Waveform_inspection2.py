"""
Single-panel spike-train figure builder with axes

Purpose
-------
Create clean figure parts for the background chapter figure on spike train
representation and firing-rate extraction.

This script can plot one selected time window and lets you turn on/off:
- raw trace
- differentiated trace
- detection threshold
- detection markers
- spike train ticks
- binned spike counts
- firing-rate bars

The figure keeps axes, but avoids looking like a full analysis plot.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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
    "SPIKE_TRAIN_RECORDING_BASENAME",
    "example_recording"
)

H5_PATH = Path(
    os.getenv(
        "SPIKE_TRAIN_H5_PATH",
        LA_RESULTS_PATH / f"{RECORDING_BASENAME}.h5"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "SPIKE_TRAIN_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "spike_train_figure_parts"
    )
)

OUTPUT_BASENAME = os.getenv(
    "SPIKE_TRAIN_OUTPUT_BASENAME",
    "spike_train_figure_part"
)

SAVE_FIGURE = True
SHOW_FIGURE = True
SAVE_DPI = 600

# Saved channel index, not hardware channel.
CHANNEL_INDEX = 0

# Time window to show.
TRACE_START_S = 79.0
TRACE_DURATION_S = 0.5

# Raw-buffer format.
RAW_BUFFER_LAYOUT = "samples_by_channels"

# Scaling and units.
RAW_SCALE = 1.0
RAW_UNIT = "mV"

# Binning.
BIN_WIDTH_MS = 50

SPIKE_TRAIN_TICK_BASE = 0.40
SPIKE_TRAIN_TICK_TOP = 0.45
REMOVE_SPIKE_TRAIN_YTICKS = True

SHOW_BIN_LINES_ON_SPIKE_TRAIN = False
BIN_LINE_COLOR = "0.80"
BIN_LINE_STYLE = "--"
BIN_LINE_WIDTH = 1.0
BIN_LINE_ALPHA = 0.9

SHOW_LEGEND = True
LEGEND_LOCATION = "upper right"
LEGEND_FRAMEON = True

# ============================================================
# WHAT TO SHOW
# ============================================================
SHOW_RAW = False
SHOW_DIFF = False
SHOW_THRESHOLD = False
SHOW_DETECTION_MARKERS = False
SHOW_SPIKE_TRAIN = True
SHOW_BINNED_COUNTS = False
SHOW_FIRING_RATE = False

# If True, raw/diff traces are normalized for easier figure assembly.
# Axes are still shown, but the y-axis becomes "Normalized signal".
NORMALIZE_TRACE_FOR_FIGURE = False

# If True, the threshold is plotted as a visually fixed line at -0.6
# when NORMALIZE_TRACE_FOR_FIGURE = True.
USE_VISUAL_THRESHOLD_IN_NORMALIZED_MODE = True

# Optional axis limits.
TRACE_YLIM = None
BIN_YLIM = None

# Figure size.
FIGSIZE_TRACE_ONLY = (7.5, 2.2)
FIGSIZE_WITH_BINNING = (7.5, 3.4)

# Styling.
USE_GRID = False
SHOW_LEGEND = True
SHOW_TITLE = False
TITLE_TEXT = "Spike-based feature extraction"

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
COLOR_THRESHOLD = "#d73027"
COLOR_MARKER = "#d73027"
COLOR_SPIKE_TRAIN = "#d73027"
COLOR_BIN_COUNTS = "0.55"
COLOR_FIRING_RATE = "0.55"


# ============================================================
# HELPERS
# ============================================================

def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if USE_GRID:
        ax.grid(True, axis="y", color="0.88", linewidth=0.45)
        ax.grid(True, axis="x", color="0.94", linewidth=0.35)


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


def normalize_signal(y, target_center=0.0, target_amplitude=1.0, percentile=98):
    y = np.asarray(y, dtype=float)
    med = np.nanmedian(y)
    scale = np.nanpercentile(np.abs(y - med), percentile)

    if not np.isfinite(scale) or scale == 0:
        return np.zeros_like(y) + target_center

    y_norm = (y - med) / scale
    y_norm = np.clip(y_norm, -1, 1)

    return target_center + target_amplitude * y_norm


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
            raise ValueError("Missing required datasets:\n" + "\n".join(missing))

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
        if raw_buffers.shape[1] == samples_per_buffer and raw_buffers.shape[2] == num_channels:
            raw_buffers = raw_buffers.copy()
            raw_buffer_shape = "samples_by_channels_3d"

        elif raw_buffers.shape[1] == num_channels and raw_buffers.shape[2] == samples_per_buffer:
            raw_buffers = np.transpose(raw_buffers, (0, 2, 1)).copy()
            raw_buffer_shape = "channels_by_samples_3d_converted"

        else:
            raise ValueError(
                f"Unexpected 3D raw_buffers shape: {raw_buffers.shape}. "
                f"Expected (n_buffers, {samples_per_buffer}, {num_channels}) "
                f"or (n_buffers, {num_channels}, {samples_per_buffer})."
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

    for b in buffer_indices:
        sample_idx = np.arange(samples_per_buffer)
        sample_time_s = raw_time_s[b] + sample_idx / sample_rate

        keep = (sample_time_s >= start_s) & (sample_time_s <= end_s)

        raw = raw_buffers[b, :, channel_index].astype(float) * RAW_SCALE

        if spike_threshold is not None:
            threshold_value = spike_threshold[b, channel_index] * RAW_SCALE
        else:
            threshold_value = np.nan

        all_time_s.append(sample_time_s[keep])
        all_raw.append(raw[keep])
        all_threshold.append(np.full(np.sum(keep), threshold_value))

    time_s = np.concatenate(all_time_s)
    raw = np.concatenate(all_raw)
    threshold = np.concatenate(all_threshold)

    order = np.argsort(time_s)

    time_s = time_s[order]
    raw = raw[order]
    threshold = threshold[order]

    diff = differentiate_signal(raw)

    return {
        "time_s": time_s,
        "plot_time_s": time_s - start_s,
        "raw": raw,
        "diff": diff,
        "threshold": threshold,
        "start_s": start_s,
        "end_s": end_s,
    }


# ============================================================
# CROSSINGS AND BINNING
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


def interpolate_diff_at_crossings(trace, crossings):
    if crossings.empty:
        return np.array([])

    return np.interp(
        crossings["plot_time_s"].to_numpy(),
        trace["plot_time_s"],
        trace["diff"],
    )


def compute_binned_spike_counts(crossings, duration_s, bin_width_ms):
    bin_width_s = bin_width_ms / 1000.0

    edges = np.arange(0, duration_s + bin_width_s, bin_width_s)
    if edges[-1] < duration_s:
        edges = np.append(edges, duration_s)

    spike_times = crossings["plot_time_s"].to_numpy() if not crossings.empty else np.array([])

    counts, _ = np.histogram(spike_times, bins=edges)
    firing_rate_hz = counts / bin_width_s

    centers = edges[:-1] + np.diff(edges) / 2

    return {
        "edges": edges,
        "centers": centers,
        "counts": counts,
        "firing_rate_hz": firing_rate_hz,
        "bin_width_s": bin_width_s,
    }


# ============================================================
# PLOT BUILDER
# ============================================================

def plot_single_panel_builder(data, trace, crossings, channel_index):
    duration_s = trace["end_s"] - trace["start_s"]

    selected_channels = data["selected_channels"]
    if selected_channels is not None and channel_index < len(selected_channels):
        hardware_channel = selected_channels[channel_index]
    else:
        hardware_channel = channel_index

    binned = compute_binned_spike_counts(
        crossings=crossings,
        duration_s=duration_s,
        bin_width_ms=BIN_WIDTH_MS,
    )

    spike_times = crossings["plot_time_s"].to_numpy() if not crossings.empty else np.array([])

    include_bottom_panel = SHOW_BINNED_COUNTS or SHOW_FIRING_RATE

    if include_bottom_panel:
        fig, (ax_trace, ax_bin) = plt.subplots(
            nrows=2,
            ncols=1,
            figsize=FIGSIZE_WITH_BINNING,
            sharex=True,
            gridspec_kw={
                "height_ratios": [2.0, 1.0],
                "hspace": 0.08,
            },
        )
    else:
        fig, ax_trace = plt.subplots(figsize=FIGSIZE_TRACE_ONLY)
        ax_bin = None

    # -----------------------------
    # Select trace values
    # -----------------------------
    t = trace["plot_time_s"]

    raw_plot = trace["raw"]
    diff_plot = trace["diff"]
    threshold_plot = trace["threshold"]

    y_label = "Signal"

    if NORMALIZE_TRACE_FOR_FIGURE:
        raw_plot = normalize_signal(trace["raw"], target_center=0.0, target_amplitude=1.0)
        diff_plot = normalize_signal(trace["diff"], target_center=0.0, target_amplitude=1.0)

        if USE_VISUAL_THRESHOLD_IN_NORMALIZED_MODE:
            threshold_plot = np.full_like(t, -0.55)
        else:
            threshold_plot = normalize_signal(trace["threshold"], target_center=0.0, target_amplitude=1.0)

        y_label = "Normalized signal"

    elif SHOW_RAW and not SHOW_DIFF:
        y_label = f"Raw signal ({RAW_UNIT})"

    elif SHOW_DIFF and not SHOW_RAW:
        y_label = f"Diff signal ({RAW_UNIT}/sample)"

    else:
        y_label = "Signal"

    # -----------------------------
    # Trace panel
    # -----------------------------
    if SHOW_RAW:
        ax_trace.plot(
            t,
            raw_plot,
            color=COLOR_RAW,
            linewidth=0.75,
            label="Raw signal",
            zorder=3,
        )

    if SHOW_DIFF:
        ax_trace.plot(
            t,
            diff_plot,
            color=COLOR_DIFF,
            linewidth=0.75,
            label="Differentiated signal",
            zorder=3,
        )

    if SHOW_THRESHOLD:
        ax_trace.plot(
            t,
            threshold_plot,
            color=COLOR_THRESHOLD,
            linestyle="--",
            linewidth=1.1,
            label="Detection threshold",
            zorder=2,
        )

    if SHOW_DETECTION_MARKERS and not crossings.empty:
        if SHOW_DIFF and not NORMALIZE_TRACE_FOR_FIGURE:
            marker_y = interpolate_diff_at_crossings(trace, crossings)
        elif SHOW_THRESHOLD:
            marker_y = np.interp(spike_times, t, threshold_plot)
        else:
            ymin, ymax = ax_trace.get_ylim()
            marker_y = np.full_like(spike_times, ymin + 0.15 * (ymax - ymin))

        ax_trace.scatter(
            spike_times,
            marker_y,
            s=22,
            facecolors="white",
            edgecolors=COLOR_MARKER,
            linewidths=1.0,
            label="Detected events",
            zorder=5,
        )

    if SHOW_SPIKE_TRAIN:
        tick_base = SPIKE_TRAIN_TICK_BASE
        tick_top = SPIKE_TRAIN_TICK_TOP

        # Only use this fixed y-axis range when the spike train is the main plot.
        spike_train_only = (
            SHOW_SPIKE_TRAIN
            and not SHOW_RAW
            and not SHOW_DIFF
            and not SHOW_THRESHOLD
            and not SHOW_DETECTION_MARKERS
        )

        if spike_train_only:
            ax_trace.set_ylim(0.35, 0.5)

            if REMOVE_SPIKE_TRAIN_YTICKS:
                ax_trace.set_yticks([])
                y_label = ""

        # Show bin boundaries behind the spike train.
        if SHOW_BIN_LINES_ON_SPIKE_TRAIN:
            for edge in binned["edges"]:
                ax_trace.axvline(
                    edge,
                    color=BIN_LINE_COLOR,
                    linestyle=BIN_LINE_STYLE,
                    linewidth=BIN_LINE_WIDTH,
                    alpha=BIN_LINE_ALPHA,
                    zorder=1,
                )

        # Show detected spike events.
        if not crossings.empty:
            ax_trace.vlines(
                spike_times,
                tick_base,
                tick_top,
                color=COLOR_SPIKE_TRAIN,
                linewidth=1.1,
                label="Spike train",
                zorder=4,
            )

    ax_trace.set_xlim(0, duration_s)

    if TRACE_YLIM is not None:
        ax_trace.set_ylim(TRACE_YLIM)

    ax_trace.set_ylabel(y_label)

    if not include_bottom_panel:
        ax_trace.set_xlabel("Time (s)")
    else:
        ax_trace.tick_params(labelbottom=False)

    if SHOW_TITLE:
        ax_trace.set_title(TITLE_TEXT, loc="left")

    clean_axis(ax_trace)

    if SHOW_LEGEND:
        legend_handles = []

        if SHOW_RAW:
            legend_handles.append(
                Line2D([0], [0],
                    color=COLOR_RAW,
                    lw=1.0,
                    label="Raw signal")
            )

        if SHOW_DIFF:
            legend_handles.append(
                Line2D([0], [0],
                    color=COLOR_DIFF,
                    lw=1.0,
                    label="Differentiated signal")
            )

        if SHOW_THRESHOLD:
            legend_handles.append(
                Line2D([0], [0],
                    color=COLOR_THRESHOLD,
                    lw=1.1,
                    linestyle="--",
                    label="Detection threshold")
            )

        if SHOW_DETECTION_MARKERS:
            legend_handles.append(
                Line2D([0], [0],
                    marker="o",
                    linestyle="None",
                    markerfacecolor="white",
                    markeredgecolor=COLOR_MARKER,
                    markeredgewidth=1.0,
                    markersize=6,
                    label="Detected events")
            )

        if SHOW_SPIKE_TRAIN:
            legend_handles.append(
                Line2D([0], [0],
                    color=COLOR_SPIKE_TRAIN,
                    lw=1.2,
                    label="Spike train")
            )

        if SHOW_BIN_LINES_ON_SPIKE_TRAIN:
            legend_handles.append(
                Line2D([0], [0],
                    color=BIN_LINE_COLOR,
                    lw=BIN_LINE_WIDTH,
                    linestyle=BIN_LINE_STYLE,
                    alpha=BIN_LINE_ALPHA,
                    label=f"{BIN_WIDTH_MS} ms bins")
            )

        if SHOW_BINNED_COUNTS:
            legend_handles.append(
                Patch(facecolor=COLOR_BIN_COUNTS,
                    edgecolor="white",
                    label="Spike count per bin")
            )

        if SHOW_FIRING_RATE:
            legend_handles.append(
                Patch(facecolor=COLOR_FIRING_RATE,
                    edgecolor="white",
                    label="Firing rate")
            )

        if legend_handles:
            ax_trace.legend(
                handles=legend_handles,
                loc=LEGEND_LOCATION,
                frameon=LEGEND_FRAMEON,
                facecolor="white",
                edgecolor="0.8",
                framealpha=0.95,
            )

    # -----------------------------
    # Binned count / firing-rate panel
    # -----------------------------
    if include_bottom_panel:
        if SHOW_BINNED_COUNTS:
            y_values = binned["counts"]
            y_label_bin = "Spike count"
            color = COLOR_BIN_COUNTS
        else:
            y_values = binned["firing_rate_hz"]
            y_label_bin = "Firing rate (Hz)"
            color = COLOR_FIRING_RATE

        ax_bin.bar(
            binned["edges"][:-1],
            y_values,
            width=np.diff(binned["edges"]),
            align="edge",
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )

        if BIN_YLIM is not None:
            ax_bin.set_ylim(BIN_YLIM)
        else:
            max_y = np.nanmax(y_values) if len(y_values) > 0 else 1
            ax_bin.set_ylim(0, max(1, max_y * 1.25))

        ax_bin.set_ylabel(y_label_bin)
        ax_bin.set_xlabel("Time (s)")
        clean_axis(ax_bin)

    fig.tight_layout()

    # -----------------------------
    # Save
    # -----------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    parts = []
    if SHOW_RAW:
        parts.append("raw")
    if SHOW_DIFF:
        parts.append("diff")
    if SHOW_THRESHOLD:
        parts.append("threshold")
    if SHOW_DETECTION_MARKERS:
        parts.append("markers")
    if SHOW_SPIKE_TRAIN:
        parts.append("spiketrain")
    if SHOW_BINNED_COUNTS:
        parts.append("counts")
    if SHOW_FIRING_RATE:
        parts.append("firingrate")

    if not parts:
        parts.append("empty")

    part_label = "_".join(parts)

    png_path = OUTPUT_DIR / (
        f"{OUTPUT_BASENAME}_{part_label}_ch{hardware_channel}_{TRACE_START_S:.1f}s.png"
    )
    pdf_path = OUTPUT_DIR / (
        f"{OUTPUT_BASENAME}_{part_label}_ch{hardware_channel}_{TRACE_START_S:.1f}s.pdf"
    )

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

    crossings = get_logged_crossings_in_window(
        data=data,
        channel_index=CHANNEL_INDEX,
        start_s=TRACE_START_S,
        end_s=TRACE_START_S + TRACE_DURATION_S,
    )

    print("\n================ SINGLE-PANEL FIGURE BUILDER ================\n")
    print(f"Raw buffer shape after reconstruction: {data['raw_buffer_shape']}")
    print(f"Saved channel index: {CHANNEL_INDEX}")

    if data["selected_channels"] is not None and CHANNEL_INDEX < len(data["selected_channels"]):
        print(f"Hardware channel: {data['selected_channels'][CHANNEL_INDEX]}")

    print(f"Window: {TRACE_START_S:.3f} to {TRACE_START_S + TRACE_DURATION_S:.3f} s")
    print(f"Window duration: {TRACE_DURATION_S:.3f} s")
    print(f"Detected threshold crossings in window: {len(crossings)}")
    print(f"Bin width: {BIN_WIDTH_MS} ms")
    print("\n=============================================================\n")

    plot_single_panel_builder(
        data=data,
        trace=trace,
        crossings=crossings,
        channel_index=CHANNEL_INDEX,
    )


if __name__ == "__main__":
    main()