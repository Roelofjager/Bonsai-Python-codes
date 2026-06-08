"""
BMI neural signal and decoder stability analysis.

This script evaluates recording stability across BMI sessions using:
1. Spike-detection threshold stability
2. Decoder threshold stability
3. EMA firing-rate stability
4. Detected spike/event-rate stability
5. Decoder output stability
6. Command-rate stability
7. Trial-level changes across the recording

Interpretation notes:
- The spike-detection threshold is negative. A threshold moving closer to zero means the
  absolute threshold magnitude decreases, making detection less strict.
- Changes in threshold can indicate changes in recording quality, but can also reflect
  neural activity changes, animal state, or adaptive recalibration.
- This analysis is descriptive and should be interpreted cautiously.

Outputs:
- One PNG and PDF stability figure per recording
- recording-level summary CSV
- channel-level summary CSV
- trial-level summary CSV
"""

from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy.stats import linregress
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# ============================================================
# USER SETTINGS
# ============================================================

RECORDINGS = [
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_260512_N1_BMI_Block1V2.h5"
        ),
        "animal": "N1",
        "animal_label": "N1 male",
        "recording_label": "N1 Block 1",
        "analysis_group": "main",
    },
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_26056_N1_BLOCK001.h5"
        ),
        "animal": "N1",
        "animal_label": "N1 male",
        "recording_label": "N1 Block 2",
        "analysis_group": "main",
    },
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_260515_N2_BLOCK001.h5"
        ),
        "animal": "N2",
        "animal_label": "N2 female",
        "recording_label": "N2 Block 1",
        "analysis_group": "main",
    },
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_260515_N2_BLOCK002.h5"
        ),
        "animal": "N2",
        "animal_label": "N2 female",
        "recording_label": "N2 Block 2",
        "analysis_group": "main",
    },

    # Optional reference recording. Set INCLUDE_REFERENCE_RECORDINGS = False below
    # if you only want the four main recordings.
    {
        "file_path": Path(
            r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_BMIControl_V2.h5"
        ),
        "animal": "N1",
        "animal_label": "N1 male",
        "recording_label": "BMIControl V2",
        "analysis_group": "reference",
    },
]

INCLUDE_REFERENCE_RECORDINGS = False

OUTPUT_DIR = Path(
    r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\bmi_stability_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_DPI = 700

# Early/late comparison fraction.
# 0.25 means first 25% versus last 25% of samples/trials.
EARLY_LATE_FRACTION = 0.25

# Threshold for calling a change "large" in the printed interpretation.
LARGE_THRESHOLD_CHANGE_PERCENT = 30.0
LARGE_FR_CHANGE_PERCENT = 30.0
LARGE_DECODER_RATE_CHANGE_PERCENT_POINTS = 15.0

# Use ACTIVE state only for trial-level decoder and command summaries.
ACTIVE_ONLY_FOR_DECODER_STATS = True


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

COLOR_CH0 = "#08306B"
COLOR_CH1 = "#238B45"
COLOR_DECODER = "black"
COLOR_CMD = "#CB181D"
COLOR_GREY = "0.45"


# ============================================================
# BASIC HELPERS
# ============================================================

def safe_name(text):
    return (
        str(text)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def read_dataset(h5, path, default=None):
    try:
        obj = h5
        for part in path.strip("/").split("/"):
            obj = obj[part]
        return np.array(obj)
    except Exception:
        return default


def read_string_dataset(h5, path, default=None):
    arr = read_dataset(h5, path, default=None)
    if arr is None:
        return default
    return read_str_array(arr)


def to_datetime_series(values):
    if values is None:
        return pd.Series(dtype="datetime64[ns]")
    return pd.to_datetime(pd.Series(values), errors="coerce")


def elapsed_minutes_from_timestamps(timestamps):
    ts = to_datetime_series(timestamps)

    if len(ts) == 0 or ts.isna().all():
        return np.arange(len(ts), dtype=float) / 60.0

    t0 = ts.dropna().iloc[0]
    elapsed = (ts - t0).dt.total_seconds() / 60.0

    # Pandas-version-safe forward fill
    elapsed = elapsed.ffill().fillna(0.0)

    return elapsed.to_numpy(dtype=float)


def finite_values(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def early_late_values(values, fraction=0.25):
    x = finite_values(values)

    if len(x) < 4:
        return np.array([]), np.array([])

    n = max(1, int(np.floor(len(x) * fraction)))
    return x[:n], x[-n:]


def percent_change(late_value, early_value):
    if not np.isfinite(early_value) or abs(early_value) < 1e-12:
        return np.nan
    return 100.0 * (late_value - early_value) / abs(early_value)


def robust_cv(values):
    x = finite_values(values)

    if len(x) == 0:
        return np.nan

    med = np.median(x)
    mad = np.median(np.abs(x - med))

    if abs(med) < 1e-12:
        return np.nan

    return 100.0 * 1.4826 * mad / abs(med)


def slope_per_minute(x_min, y):
    x = np.asarray(x_min, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)

    if np.sum(mask) < 3:
        return {
            "slope_per_min": np.nan,
            "p_value": np.nan,
            "r_squared": np.nan,
        }

    x = x[mask]
    y = y[mask]

    if SCIPY_AVAILABLE:
        reg = linregress(x, y)
        return {
            "slope_per_min": float(reg.slope),
            "p_value": float(reg.pvalue),
            "r_squared": float(reg.rvalue ** 2),
        }

    coef = np.polyfit(x, y, 1)
    return {
        "slope_per_min": float(coef[0]),
        "p_value": np.nan,
        "r_squared": np.nan,
    }


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="0.86", linewidth=0.45)
    ax.grid(True, axis="x", color="0.93", linewidth=0.35)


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


def get_channel_color(ch):
    if ch == 0:
        return COLOR_CH0
    if ch == 1:
        return COLOR_CH1
    return "0.35"


# ============================================================
# HDF5 LOADING
# ============================================================

def load_recording(file_path):
    with h5py.File(file_path, "r") as h5:
        meta = {}

        if "meta" in h5:
            for key in h5["meta"].attrs.keys():
                value = h5["meta"].attrs[key]
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                meta[key] = value

        timestamps = read_string_dataset(h5, "/timestamps", default=None)
        firing_rate = read_dataset(h5, "/firing_rate", default=None)
        thr_hi_hist = read_dataset(h5, "/thr_hi_hist", default=None)
        thr_lo_hist = read_dataset(h5, "/thr_lo_hist", default=None)

        spike_threshold = read_dataset(h5, "/neural/spike_threshold", default=None)
        spike_threshold_timestamps = read_string_dataset(
            h5,
            "/neural/spike_threshold_timestamps",
            default=None,
        )

        spike_crossing_channel = read_dataset(h5, "/neural/spike_crossing_channel", default=None)
        spike_crossing_sample = read_dataset(h5, "/neural/spike_crossing_sample", default=None)
        spike_crossing_time = read_string_dataset(h5, "/neural/spike_crossing_time", default=None)

        viz = {}
        if "viz" in h5:
            for key in [
                "timestamps",
                "trial_counter",
                "trial_state",
                "ema_fr",
                "thr_hi",
                "thr_lo",
                "decision",
                "cmd",
                "motor_pos",
                "target_pos",
                "current_raw_buffer_index",
            ]:
                path = f"/viz/{key}"
                if key in ["timestamps", "trial_state", "cmd"]:
                    viz[key] = read_string_dataset(h5, path, default=None)
                else:
                    viz[key] = read_dataset(h5, path, default=None)

        motor = {}
        if "motor" in h5:
            for key in ["step_t", "step_dir", "step_pos", "step_src", "sampled_position"]:
                path = f"/motor/{key}"
                if key in ["step_t", "step_dir", "step_src"]:
                    motor[key] = read_string_dataset(h5, path, default=None)
                else:
                    motor[key] = read_dataset(h5, path, default=None)

        trial = {}
        if "trial" in h5:
            for key in ["end_t", "end_counter", "end_reason"]:
                path = f"/trial/{key}"
                if key in ["end_t", "end_reason"]:
                    trial[key] = read_string_dataset(h5, path, default=None)
                else:
                    trial[key] = read_dataset(h5, path, default=None)

    return {
        "meta": meta,
        "timestamps": timestamps,
        "firing_rate": firing_rate,
        "thr_hi_hist": thr_hi_hist,
        "thr_lo_hist": thr_lo_hist,
        "spike_threshold": spike_threshold,
        "spike_threshold_timestamps": spike_threshold_timestamps,
        "spike_crossing_channel": spike_crossing_channel,
        "spike_crossing_sample": spike_crossing_sample,
        "spike_crossing_time": spike_crossing_time,
        "viz": viz,
        "motor": motor,
        "trial": trial,
    }


def normalize_2d(arr):
    if arr is None:
        return None

    arr = np.asarray(arr, dtype=float)

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    return arr


# ============================================================
# SUMMARY BUILDING
# ============================================================

def make_sample_level_table(data, rec_meta):
    firing_rate = normalize_2d(data["firing_rate"])
    thr_hi = normalize_2d(data["thr_hi_hist"])
    thr_lo = normalize_2d(data["thr_lo_hist"])

    if firing_rate is None:
        return pd.DataFrame()

    n = len(firing_rate)

    timestamps = data["timestamps"]
    if timestamps is None or len(timestamps) != n:
        timestamps = np.array([""] * n)

    elapsed_min = elapsed_minutes_from_timestamps(timestamps)

    rows = []

    n_channels = firing_rate.shape[1]

    for ch in range(n_channels):
        for i in range(n):
            rows.append({
                "recording_label": rec_meta["recording_label"],
                "animal": rec_meta["animal"],
                "analysis_group": rec_meta["analysis_group"],
                "sample_index": i,
                "elapsed_min": elapsed_min[i],
                "channel": ch,
                "ema_firing_rate_hz": firing_rate[i, ch],
                "decoder_thr_hi": thr_hi[i, ch] if thr_hi is not None and i < len(thr_hi) and ch < thr_hi.shape[1] else np.nan,
                "decoder_thr_lo": thr_lo[i, ch] if thr_lo is not None and i < len(thr_lo) and ch < thr_lo.shape[1] else np.nan,
            })

    return pd.DataFrame(rows)


def make_viz_table(data, rec_meta):
    viz = data["viz"]

    if not viz or viz.get("timestamps") is None:
        return pd.DataFrame()

    n = len(viz["timestamps"])

    def get_array(name, default=np.nan):
        value = viz.get(name, None)
        if value is None or len(value) != n:
            return np.full(n, default)
        return value

    timestamps = viz["timestamps"]
    elapsed_min = elapsed_minutes_from_timestamps(timestamps)

    trial_state = get_array("trial_state", default="")
    cmd = get_array("cmd", default="")
    trial_counter = get_array("trial_counter", default=np.nan)
    decision = get_array("decision", default=np.nan)

    df = pd.DataFrame({
        "recording_label": rec_meta["recording_label"],
        "animal": rec_meta["animal"],
        "analysis_group": rec_meta["analysis_group"],
        "viz_index": np.arange(n),
        "timestamp": timestamps,
        "elapsed_min": elapsed_min,
        "trial_counter": pd.to_numeric(trial_counter, errors="coerce"),
        "trial_state": trial_state.astype(str),
        "decision": pd.to_numeric(decision, errors="coerce"),
        "cmd": cmd.astype(str),
    })

    df["is_active"] = df["trial_state"] == "ACTIVE"
    df["nonzero_decoder"] = df["decision"].fillna(0).abs() > 0
    df["directional_cmd"] = df["cmd"].isin(["F", "B"])

    return df


def make_spike_threshold_table(data, rec_meta):
    spike_threshold = normalize_2d(data["spike_threshold"])

    if spike_threshold is None:
        return pd.DataFrame()

    n = len(spike_threshold)
    timestamps = data["spike_threshold_timestamps"]

    if timestamps is None or len(timestamps) != n:
        timestamps = np.array([""] * n)

    elapsed_min = elapsed_minutes_from_timestamps(timestamps)

    rows = []

    for ch in range(spike_threshold.shape[1]):
        for i in range(n):
            thr = spike_threshold[i, ch]
            rows.append({
                "recording_label": rec_meta["recording_label"],
                "animal": rec_meta["animal"],
                "analysis_group": rec_meta["analysis_group"],
                "sample_index": i,
                "elapsed_min": elapsed_min[i],
                "channel": ch,
                "spike_threshold": thr,
                "abs_spike_threshold": abs(thr) if np.isfinite(thr) else np.nan,
            })

    return pd.DataFrame(rows)


def make_spike_event_rate_table(data, rec_meta):
    channels = data["spike_crossing_channel"]
    samples = data["spike_crossing_sample"]

    if channels is None or samples is None:
        return pd.DataFrame()

    channels = np.asarray(channels, dtype=int)
    samples = np.asarray(samples, dtype=float)

    sample_rate = float(data["meta"].get("sample_rate", 20000))
    samples_per_buffer = float(data["meta"].get("samples_per_buffer", 4096))

    # Convert global sample number to approximate time in minutes.
    elapsed_min = samples / sample_rate / 60.0

    df = pd.DataFrame({
        "recording_label": rec_meta["recording_label"],
        "animal": rec_meta["animal"],
        "analysis_group": rec_meta["analysis_group"],
        "channel": channels,
        "global_sample": samples,
        "elapsed_min": elapsed_min,
    })

    # Bin into 1-minute bins.
    df["minute_bin"] = np.floor(df["elapsed_min"]).astype(int)

    rate_rows = []

    duration_min = max(1, int(np.ceil(df["elapsed_min"].max()))) if len(df) else 1
    all_channels = sorted(df["channel"].dropna().unique())

    for ch in all_channels:
        ch_df = df[df["channel"] == ch].copy()
        counts = ch_df.groupby("minute_bin").size()

        for minute_bin in range(duration_min + 1):
            n_events = int(counts.get(minute_bin, 0))
            rate_rows.append({
                "recording_label": rec_meta["recording_label"],
                "animal": rec_meta["animal"],
                "analysis_group": rec_meta["analysis_group"],
                "channel": ch,
                "minute_bin": minute_bin,
                "elapsed_min": minute_bin + 0.5,
                "spike_event_rate_hz": n_events / 60.0,
                "n_events": n_events,
            })

    return pd.DataFrame(rate_rows)


def make_trial_level_table(viz_df, sample_df, spike_thr_df, rec_meta):
    if viz_df.empty:
        return pd.DataFrame()

    use = viz_df.copy()

    if ACTIVE_ONLY_FOR_DECODER_STATS:
        use = use[use["is_active"]].copy()

    use = use[pd.notna(use["trial_counter"])]
    use = use[use["trial_counter"] > 0].copy()

    if use.empty:
        return pd.DataFrame()

    trial_rows = []

    for trial_counter, g in use.groupby("trial_counter"):
        trial_counter = int(trial_counter)

        t_min_start = g["elapsed_min"].min()
        t_min_end = g["elapsed_min"].max()
        duration_min = max((t_min_end - t_min_start), 1e-9)

        row = {
            "recording_label": rec_meta["recording_label"],
            "animal": rec_meta["animal"],
            "analysis_group": rec_meta["analysis_group"],
            "trial_counter": trial_counter,
            "trial_elapsed_start_min": t_min_start,
            "trial_elapsed_end_min": t_min_end,
            "trial_duration_min_from_viz": duration_min,
            "n_viz_samples": len(g),
            "nonzero_decoder_fraction_percent": 100.0 * g["nonzero_decoder"].mean(),
            "directional_command_count": int(g["directional_cmd"].sum()),
            "directional_command_rate_per_min": int(g["directional_cmd"].sum()) / duration_min,
            "mean_abs_decision": g["decision"].abs().mean(),
        }

        # Add sample-level firing-rate and decoder-threshold summaries by time window.
        if not sample_df.empty:
            s = sample_df[
                (sample_df["elapsed_min"] >= t_min_start) &
                (sample_df["elapsed_min"] <= t_min_end)
            ].copy()

            for ch, ch_s in s.groupby("channel"):
                row[f"ch{int(ch)}_median_fr_hz"] = ch_s["ema_firing_rate_hz"].median()
                row[f"ch{int(ch)}_median_decoder_thr_hi"] = ch_s["decoder_thr_hi"].median()
                row[f"ch{int(ch)}_median_decoder_thr_lo"] = ch_s["decoder_thr_lo"].median()

        if not spike_thr_df.empty:
            st = spike_thr_df[
                (spike_thr_df["elapsed_min"] >= t_min_start) &
                (spike_thr_df["elapsed_min"] <= t_min_end)
            ].copy()

            for ch, ch_st in st.groupby("channel"):
                row[f"ch{int(ch)}_median_abs_spike_threshold"] = ch_st["abs_spike_threshold"].median()

        trial_rows.append(row)

    return pd.DataFrame(trial_rows)


def summarize_channel_stability(sample_df, spike_thr_df, spike_rate_df, rec_meta):
    rows = []

    channels = sorted(set(sample_df["channel"].unique()) if not sample_df.empty else [])

    if not spike_thr_df.empty:
        channels = sorted(set(channels).union(set(spike_thr_df["channel"].unique())))

    if not spike_rate_df.empty:
        channels = sorted(set(channels).union(set(spike_rate_df["channel"].unique())))

    for ch in channels:
        row = {
            "recording_label": rec_meta["recording_label"],
            "animal": rec_meta["animal"],
            "analysis_group": rec_meta["analysis_group"],
            "channel": int(ch),
        }

        # Spike threshold stability.
        if not spike_thr_df.empty:
            st = spike_thr_df[spike_thr_df["channel"] == ch].copy()
            y = st["abs_spike_threshold"].to_numpy(dtype=float)
            x = st["elapsed_min"].to_numpy(dtype=float)

            early, late = early_late_values(y, EARLY_LATE_FRACTION)

            row["spike_thr_abs_median"] = np.nanmedian(y)
            row["spike_thr_abs_q1"] = np.nanpercentile(y, 25)
            row["spike_thr_abs_q3"] = np.nanpercentile(y, 75)
            row["spike_thr_abs_early_median"] = np.nanmedian(early) if len(early) else np.nan
            row["spike_thr_abs_late_median"] = np.nanmedian(late) if len(late) else np.nan
            row["spike_thr_abs_early_late_change_percent"] = percent_change(
                row["spike_thr_abs_late_median"],
                row["spike_thr_abs_early_median"],
            )
            row["spike_thr_abs_robust_cv_percent"] = robust_cv(y)

            reg = slope_per_minute(x, y)
            row["spike_thr_abs_slope_per_min"] = reg["slope_per_min"]
            row["spike_thr_abs_regression_p"] = reg["p_value"]
            row["spike_thr_abs_regression_r2"] = reg["r_squared"]

        # Firing-rate stability.
        if not sample_df.empty:
            s = sample_df[sample_df["channel"] == ch].copy()
            y = s["ema_firing_rate_hz"].to_numpy(dtype=float)
            x = s["elapsed_min"].to_numpy(dtype=float)

            early, late = early_late_values(y, EARLY_LATE_FRACTION)

            row["fr_median_hz"] = np.nanmedian(y)
            row["fr_q1_hz"] = np.nanpercentile(y, 25)
            row["fr_q3_hz"] = np.nanpercentile(y, 75)
            row["fr_early_median_hz"] = np.nanmedian(early) if len(early) else np.nan
            row["fr_late_median_hz"] = np.nanmedian(late) if len(late) else np.nan
            row["fr_early_late_change_percent"] = percent_change(
                row["fr_late_median_hz"],
                row["fr_early_median_hz"],
            )
            row["fr_robust_cv_percent"] = robust_cv(y)

            reg = slope_per_minute(x, y)
            row["fr_slope_hz_per_min"] = reg["slope_per_min"]
            row["fr_regression_p"] = reg["p_value"]
            row["fr_regression_r2"] = reg["r_squared"]

            # Decoder threshold width.
            thr_width = s["decoder_thr_hi"].to_numpy(dtype=float) - s["decoder_thr_lo"].to_numpy(dtype=float)
            early_w, late_w = early_late_values(thr_width, EARLY_LATE_FRACTION)

            row["decoder_thr_width_median"] = np.nanmedian(thr_width)
            row["decoder_thr_width_early_median"] = np.nanmedian(early_w) if len(early_w) else np.nan
            row["decoder_thr_width_late_median"] = np.nanmedian(late_w) if len(late_w) else np.nan
            row["decoder_thr_width_change_percent"] = percent_change(
                row["decoder_thr_width_late_median"],
                row["decoder_thr_width_early_median"],
            )

        # Spike event rate.
        if not spike_rate_df.empty:
            sr = spike_rate_df[spike_rate_df["channel"] == ch].copy()

            if not sr.empty:
                y = sr["spike_event_rate_hz"].to_numpy(dtype=float)
                x = sr["elapsed_min"].to_numpy(dtype=float)
                early, late = early_late_values(y, EARLY_LATE_FRACTION)

                row["spike_event_rate_median_hz"] = np.nanmedian(y)
                row["spike_event_rate_early_median_hz"] = np.nanmedian(early) if len(early) else np.nan
                row["spike_event_rate_late_median_hz"] = np.nanmedian(late) if len(late) else np.nan
                row["spike_event_rate_change_percent"] = percent_change(
                    row["spike_event_rate_late_median_hz"],
                    row["spike_event_rate_early_median_hz"],
                )

                reg = slope_per_minute(x, y)
                row["spike_event_rate_slope_hz_per_min"] = reg["slope_per_min"]
                row["spike_event_rate_regression_p"] = reg["p_value"]
                row["spike_event_rate_regression_r2"] = reg["r_squared"]

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_recording_stability(viz_df, trial_df, channel_summary, rec_meta, data):
    row = {
        "recording_label": rec_meta["recording_label"],
        "animal": rec_meta["animal"],
        "animal_label": rec_meta["animal_label"],
        "analysis_group": rec_meta["analysis_group"],
        "file": str(rec_meta["file_path"]),
    }

    # Metadata
    meta = data["meta"]
    row["sample_rate"] = meta.get("sample_rate", np.nan)
    row["samples_per_buffer"] = meta.get("samples_per_buffer", np.nan)
    row["selected_channels"] = str(meta.get("selected_channels", ""))
    row["num_channels"] = meta.get("num_channels", np.nan)

    if not viz_df.empty:
        active = viz_df[viz_df["is_active"]].copy()
        use = active if ACTIVE_ONLY_FOR_DECODER_STATS else viz_df.copy()

        row["runtime_min"] = viz_df["elapsed_min"].max() - viz_df["elapsed_min"].min()
        row["n_viz_samples"] = len(viz_df)
        row["n_active_viz_samples"] = len(active)
        row["active_fraction_percent"] = 100.0 * len(active) / len(viz_df) if len(viz_df) else np.nan
        row["nonzero_decoder_fraction_percent"] = 100.0 * use["nonzero_decoder"].mean() if len(use) else np.nan
        row["directional_command_count"] = int(use["directional_cmd"].sum()) if len(use) else 0

        duration_min = max(use["elapsed_min"].max() - use["elapsed_min"].min(), 1e-9) if len(use) else np.nan
        row["directional_command_rate_per_min"] = row["directional_command_count"] / duration_min if np.isfinite(duration_min) else np.nan

        # Early/late decoder activity.
        if len(use) >= 4:
            use_sorted = use.sort_values("elapsed_min")
            n = max(1, int(np.floor(len(use_sorted) * EARLY_LATE_FRACTION)))

            early = use_sorted.iloc[:n]
            late = use_sorted.iloc[-n:]

            row["nonzero_decoder_early_percent"] = 100.0 * early["nonzero_decoder"].mean()
            row["nonzero_decoder_late_percent"] = 100.0 * late["nonzero_decoder"].mean()
            row["nonzero_decoder_late_minus_early_percent_points"] = (
                row["nonzero_decoder_late_percent"] - row["nonzero_decoder_early_percent"]
            )

            row["command_rate_early_per_min"] = early["directional_cmd"].sum() / max(
                early["elapsed_min"].max() - early["elapsed_min"].min(),
                1e-9,
            )

            row["command_rate_late_per_min"] = late["directional_cmd"].sum() / max(
                late["elapsed_min"].max() - late["elapsed_min"].min(),
                1e-9,
            )

            row["command_rate_late_minus_early_per_min"] = (
                row["command_rate_late_per_min"] - row["command_rate_early_per_min"]
            )

    if not trial_df.empty:
        row["n_trials_with_active_samples"] = len(trial_df)
        row["median_trial_nonzero_decoder_percent"] = trial_df["nonzero_decoder_fraction_percent"].median()
        row["median_trial_command_count"] = trial_df["directional_command_count"].median()

        reg = slope_per_minute(
            trial_df["trial_counter"].to_numpy(dtype=float),
            trial_df["nonzero_decoder_fraction_percent"].to_numpy(dtype=float),
        )
        row["trial_nonzero_decoder_slope_percent_per_trial"] = reg["slope_per_min"]
        row["trial_nonzero_decoder_regression_p"] = reg["p_value"]
        row["trial_nonzero_decoder_regression_r2"] = reg["r_squared"]

    # Overall channel-level stability flags.
    if not channel_summary.empty:
        spike_changes = channel_summary["spike_thr_abs_early_late_change_percent"].dropna()
        fr_changes = channel_summary["fr_early_late_change_percent"].dropna()

        row["max_abs_spike_threshold_change_percent"] = spike_changes.abs().max() if len(spike_changes) else np.nan
        row["max_abs_fr_change_percent"] = fr_changes.abs().max() if len(fr_changes) else np.nan

    return pd.DataFrame([row])


# ============================================================
# INTERPRETATION PRINTING
# ============================================================

def classify_stability(recording_summary, channel_summary):
    comments = []

    label = recording_summary["recording_label"].iloc[0]

    max_thr_change = recording_summary.get("max_abs_spike_threshold_change_percent", pd.Series([np.nan])).iloc[0]
    max_fr_change = recording_summary.get("max_abs_fr_change_percent", pd.Series([np.nan])).iloc[0]
    dec_change = recording_summary.get("nonzero_decoder_late_minus_early_percent_points", pd.Series([np.nan])).iloc[0]

    if np.isfinite(max_thr_change):
        if max_thr_change >= LARGE_THRESHOLD_CHANGE_PERCENT:
            comments.append(
                f"large spike-threshold change detected (maximum early-late change {max_thr_change:.1f}%)"
            )
        else:
            comments.append(
                f"spike-threshold magnitude was relatively stable by the selected criterion (maximum early-late change {max_thr_change:.1f}%)"
            )
    else:
        comments.append("spike-threshold stability could not be evaluated because /neural/spike_threshold was not available")

    if np.isfinite(max_fr_change):
        if max_fr_change >= LARGE_FR_CHANGE_PERCENT:
            comments.append(
                f"large firing-rate change detected (maximum early-late change {max_fr_change:.1f}%)"
            )
        else:
            comments.append(
                f"EMA firing rates were relatively stable by the selected criterion (maximum early-late change {max_fr_change:.1f}%)"
            )
    else:
        comments.append("firing-rate stability could not be evaluated")

    if np.isfinite(dec_change):
        if abs(dec_change) >= LARGE_DECODER_RATE_CHANGE_PERCENT_POINTS:
            direction = "increased" if dec_change > 0 else "decreased"
            comments.append(
                f"non-zero decoder output {direction} across the recording by {abs(dec_change):.1f} percentage points"
            )
        else:
            comments.append(
                f"non-zero decoder output changed modestly across the recording ({dec_change:+.1f} percentage points)"
            )
    else:
        comments.append("decoder-output stability could not be evaluated")

    return f"{label}: " + "; ".join(comments) + "."


def print_recording_report(recording_summary, channel_summary, trial_df):
    label = recording_summary["recording_label"].iloc[0]

    print("\n" + "=" * 100)
    print(f"BMI STABILITY SUMMARY: {label}")
    print("=" * 100)

    rs = recording_summary.iloc[0]

    print("\n--- Recording-level summary ---")
    for key in [
        "runtime_min",
        "n_viz_samples",
        "n_active_viz_samples",
        "active_fraction_percent",
        "nonzero_decoder_fraction_percent",
        "nonzero_decoder_early_percent",
        "nonzero_decoder_late_percent",
        "nonzero_decoder_late_minus_early_percent_points",
        "directional_command_count",
        "directional_command_rate_per_min",
        "command_rate_early_per_min",
        "command_rate_late_per_min",
        "command_rate_late_minus_early_per_min",
        "n_trials_with_active_samples",
        "median_trial_nonzero_decoder_percent",
        "median_trial_command_count",
    ]:
        if key in recording_summary.columns:
            val = rs[key]
            if isinstance(val, (float, np.floating)):
                print(f"{key}: {val:.3f}")
            else:
                print(f"{key}: {val}")

    print("\n--- Channel-level stability ---")
    if channel_summary.empty:
        print("No channel-level stability data available.")
    else:
        cols = [
            "channel",
            "spike_thr_abs_early_median",
            "spike_thr_abs_late_median",
            "spike_thr_abs_early_late_change_percent",
            "spike_thr_abs_robust_cv_percent",
            "fr_early_median_hz",
            "fr_late_median_hz",
            "fr_early_late_change_percent",
            "fr_robust_cv_percent",
            "decoder_thr_width_early_median",
            "decoder_thr_width_late_median",
            "decoder_thr_width_change_percent",
            "spike_event_rate_early_median_hz",
            "spike_event_rate_late_median_hz",
            "spike_event_rate_change_percent",
        ]
        cols = [c for c in cols if c in channel_summary.columns]
        print(channel_summary[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n--- Trial-level trend summary ---")
    if trial_df.empty:
        print("No trial-level ACTIVE samples available.")
    else:
        print(f"Trials summarized: {len(trial_df)}")
        print(
            f"Trial-level non-zero decoder fraction: median "
            f"{trial_df['nonzero_decoder_fraction_percent'].median():.2f}%, "
            f"IQR {trial_df['nonzero_decoder_fraction_percent'].quantile(0.25):.2f}% to "
            f"{trial_df['nonzero_decoder_fraction_percent'].quantile(0.75):.2f}%"
        )
        print(
            f"Directional commands per trial: median "
            f"{trial_df['directional_command_count'].median():.1f}, "
            f"IQR {trial_df['directional_command_count'].quantile(0.25):.1f} to "
            f"{trial_df['directional_command_count'].quantile(0.75):.1f}"
        )

    print("\n--- Thesis-friendly interpretation ---")
    print(classify_stability(recording_summary, channel_summary))

    print("=" * 100 + "\n")


# ============================================================
# FIGURE
# ============================================================

def plot_stability_figure(
    rec_meta,
    sample_df,
    viz_df,
    spike_thr_df,
    spike_rate_df,
    trial_df,
):
    label = rec_meta["recording_label"]
    label_safe = safe_name(label)

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(13.2, 9.4),
        gridspec_kw={
            "height_ratios": [1.0, 1.0, 1.0],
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
        f"BMI neural and decoder stability: {label}",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    # A. Spike-detection threshold magnitude.
    if not spike_thr_df.empty:
        for ch, d in spike_thr_df.groupby("channel"):
            d = d.sort_values("elapsed_min")
            ax_a.plot(
                d["elapsed_min"],
                d["abs_spike_threshold"],
                color=get_channel_color(int(ch)),
                linewidth=1.2,
                alpha=0.9,
                label=f"Channel {int(ch)}",
            )

        ax_a.set_title("Spike-detection threshold magnitude", loc="left")
        ax_a.set_xlabel("Time (min)")
        ax_a.set_ylabel("|Spike threshold|")
        ax_a.legend(frameon=True, facecolor="white", edgecolor="0.85", fontsize=7.4)
    else:
        ax_a.text(0.5, 0.5, "No /neural/spike_threshold data", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_title("Spike-detection threshold magnitude", loc="left")

    clean_axis(ax_a)
    add_panel_label(ax_a, "A")

    # B. EMA firing rates.
    if not sample_df.empty:
        for ch, d in sample_df.groupby("channel"):
            d = d.sort_values("elapsed_min")
            ax_b.plot(
                d["elapsed_min"],
                d["ema_firing_rate_hz"],
                color=get_channel_color(int(ch)),
                linewidth=1.0,
                alpha=0.85,
                label=f"Channel {int(ch)}",
            )

        ax_b.set_title("EMA firing-rate estimates", loc="left")
        ax_b.set_xlabel("Time (min)")
        ax_b.set_ylabel("EMA firing rate (Hz)")
        ax_b.legend(frameon=True, facecolor="white", edgecolor="0.85", fontsize=7.4)
    else:
        ax_b.text(0.5, 0.5, "No firing-rate data", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_title("EMA firing-rate estimates", loc="left")

    clean_axis(ax_b)
    add_panel_label(ax_b, "B")

    # C. Decoder thresholds.
    if not sample_df.empty:
        for ch, d in sample_df.groupby("channel"):
            d = d.sort_values("elapsed_min")
            color = get_channel_color(int(ch))

            ax_c.plot(
                d["elapsed_min"],
                d["decoder_thr_hi"],
                color=color,
                linewidth=1.0,
                alpha=0.9,
                label=f"Ch {int(ch)} high",
            )
            ax_c.plot(
                d["elapsed_min"],
                d["decoder_thr_lo"],
                color=color,
                linewidth=1.0,
                alpha=0.55,
                linestyle="--",
                label=f"Ch {int(ch)} low",
            )

        ax_c.set_title("Adaptive decoder thresholds", loc="left")
        ax_c.set_xlabel("Time (min)")
        ax_c.set_ylabel("Firing-rate threshold (Hz)")
        ax_c.legend(frameon=True, facecolor="white", edgecolor="0.85", fontsize=7.0, ncol=2)
    else:
        ax_c.text(0.5, 0.5, "No decoder-threshold data", ha="center", va="center", transform=ax_c.transAxes)
        ax_c.set_title("Adaptive decoder thresholds", loc="left")

    clean_axis(ax_c)
    add_panel_label(ax_c, "C")

    # D. Decoder output and commands over time.
    if not viz_df.empty:
        use = viz_df[viz_df["is_active"]].copy() if ACTIVE_ONLY_FOR_DECODER_STATS else viz_df.copy()

        if not use.empty:
            # Rolling window over samples.
            use = use.sort_values("elapsed_min").reset_index(drop=True)
            window = max(5, int(len(use) * 0.04))

            use["nonzero_decoder_percent_roll"] = (
                use["nonzero_decoder"]
                .astype(float)
                .rolling(window=window, min_periods=1, center=True)
                .mean() * 100.0
            )
            use["cmd_percent_roll"] = (
                use["directional_cmd"]
                .astype(float)
                .rolling(window=window, min_periods=1, center=True)
                .mean() * 100.0
            )

            ax_d.plot(
                use["elapsed_min"],
                use["nonzero_decoder_percent_roll"],
                color=COLOR_DECODER,
                linewidth=1.2,
                label="Non-zero decoder output",
            )

            ax_d.plot(
                use["elapsed_min"],
                use["cmd_percent_roll"],
                color=COLOR_CMD,
                linewidth=1.2,
                label="Directional command samples",
            )

            ax_d.set_ylim(0, 100)
            ax_d.set_title("Decoder and command activity", loc="left")
            ax_d.set_xlabel("Time (min)")
            ax_d.set_ylabel("Rolling fraction (%)")
            ax_d.legend(frameon=True, facecolor="white", edgecolor="0.85", fontsize=7.4)
        else:
            ax_d.text(0.5, 0.5, "No ACTIVE decoder samples", ha="center", va="center", transform=ax_d.transAxes)
            ax_d.set_title("Decoder and command activity", loc="left")
    else:
        ax_d.text(0.5, 0.5, "No /viz data", ha="center", va="center", transform=ax_d.transAxes)
        ax_d.set_title("Decoder and command activity", loc="left")

    clean_axis(ax_d)
    add_panel_label(ax_d, "D")

    # E. Spike event rate.
    if not spike_rate_df.empty:
        for ch, d in spike_rate_df.groupby("channel"):
            d = d.sort_values("elapsed_min")
            ax_e.plot(
                d["elapsed_min"],
                d["spike_event_rate_hz"],
                color=get_channel_color(int(ch)),
                linewidth=1.2,
                marker="o",
                markersize=3.0,
                alpha=0.85,
                label=f"Channel {int(ch)}",
            )

        ax_e.set_title("Detected event rate per minute", loc="left")
        ax_e.set_xlabel("Time (min)")
        ax_e.set_ylabel("Event rate (Hz)")
        ax_e.legend(frameon=True, facecolor="white", edgecolor="0.85", fontsize=7.4)
    else:
        ax_e.text(0.5, 0.5, "No spike-crossing event data", ha="center", va="center", transform=ax_e.transAxes)
        ax_e.set_title("Detected event rate per minute", loc="left")

    clean_axis(ax_e)
    add_panel_label(ax_e, "E")

    # F. Trial-level stability.
    if not trial_df.empty:
        ax_f.plot(
            trial_df["trial_counter"],
            trial_df["nonzero_decoder_fraction_percent"],
            color=COLOR_DECODER,
            linewidth=1.1,
            marker="o",
            markersize=3.8,
            alpha=0.85,
            label="Non-zero decoder output",
        )

        ax_f_2 = ax_f.twinx()
        ax_f_2.plot(
            trial_df["trial_counter"],
            trial_df["directional_command_count"],
            color=COLOR_CMD,
            linewidth=1.1,
            marker="s",
            markersize=3.4,
            alpha=0.75,
            label="Commands per trial",
        )

        ax_f.set_title("Trial-level decoder activity", loc="left")
        ax_f.set_xlabel("Trial number")
        ax_f.set_ylabel("Non-zero decoder samples (%)")
        ax_f_2.set_ylabel("Directional commands per trial")

        lines1, labels1 = ax_f.get_legend_handles_labels()
        lines2, labels2 = ax_f_2.get_legend_handles_labels()
        ax_f.legend(
            lines1 + lines2,
            labels1 + labels2,
            frameon=True,
            facecolor="white",
            edgecolor="0.85",
            fontsize=7.4,
            loc="upper right",
        )

        ax_f_2.spines["top"].set_visible(False)
        ax_f_2.grid(False)
    else:
        ax_f.text(0.5, 0.5, "No trial-level data", ha="center", va="center", transform=ax_f.transAxes)
        ax_f.set_title("Trial-level decoder activity", loc="left")

    clean_axis(ax_f)
    add_panel_label(ax_f, "F")

    fig.subplots_adjust(
        left=0.08,
        right=0.92,
        top=0.92,
        bottom=0.08,
    )

    png_path = OUTPUT_DIR / f"{label_safe}_bmi_stability.png"
    pdf_path = OUTPUT_DIR / f"{label_safe}_bmi_stability.pdf"

    fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    print(f"[SAVED] {png_path}")
    print(f"[SAVED] {pdf_path}")

    plt.show()


# ============================================================
# MAIN
# ============================================================

def main():
    all_recording_summaries = []
    all_channel_summaries = []
    all_trial_summaries = []
    all_sample_tables = []
    all_spike_threshold_tables = []

    selected_recordings = [
        r for r in RECORDINGS
        if INCLUDE_REFERENCE_RECORDINGS or r.get("analysis_group", "main") == "main"
    ]

    print("\n" + "#" * 100)
    print("STARTING BMI STABILITY ANALYSIS")
    print("#" * 100)

    for rec_meta in selected_recordings:
        label = rec_meta["recording_label"]
        fp = rec_meta["file_path"]

        print("\n" + "-" * 100)
        print(f"Loading {label}")
        print(fp)
        print("-" * 100)

        if not fp.exists():
            print(f"[WARNING] File does not exist, skipping:\n{fp}")
            continue

        data = load_recording(fp)

        sample_df = make_sample_level_table(data, rec_meta)
        viz_df = make_viz_table(data, rec_meta)
        spike_thr_df = make_spike_threshold_table(data, rec_meta)
        spike_rate_df = make_spike_event_rate_table(data, rec_meta)

        trial_df = make_trial_level_table(
            viz_df=viz_df,
            sample_df=sample_df,
            spike_thr_df=spike_thr_df,
            rec_meta=rec_meta,
        )

        channel_summary = summarize_channel_stability(
            sample_df=sample_df,
            spike_thr_df=spike_thr_df,
            spike_rate_df=spike_rate_df,
            rec_meta=rec_meta,
        )

        recording_summary = summarize_recording_stability(
            viz_df=viz_df,
            trial_df=trial_df,
            channel_summary=channel_summary,
            rec_meta=rec_meta,
            data=data,
        )

        print_recording_report(recording_summary, channel_summary, trial_df)

        plot_stability_figure(
            rec_meta=rec_meta,
            sample_df=sample_df,
            viz_df=viz_df,
            spike_thr_df=spike_thr_df,
            spike_rate_df=spike_rate_df,
            trial_df=trial_df,
        )

        all_recording_summaries.append(recording_summary)
        all_channel_summaries.append(channel_summary)
        all_trial_summaries.append(trial_df)
        all_sample_tables.append(sample_df)
        all_spike_threshold_tables.append(spike_thr_df)

    if not all_recording_summaries:
        raise RuntimeError("No recordings were analysed.")

    recording_summary_all = pd.concat(all_recording_summaries, ignore_index=True)
    channel_summary_all = pd.concat(all_channel_summaries, ignore_index=True) if all_channel_summaries else pd.DataFrame()
    trial_summary_all = pd.concat(all_trial_summaries, ignore_index=True) if all_trial_summaries else pd.DataFrame()
    sample_table_all = pd.concat(all_sample_tables, ignore_index=True) if all_sample_tables else pd.DataFrame()
    spike_threshold_all = pd.concat(all_spike_threshold_tables, ignore_index=True) if all_spike_threshold_tables else pd.DataFrame()

    recording_summary_path = OUTPUT_DIR / "bmi_stability_recording_summary.csv"
    channel_summary_path = OUTPUT_DIR / "bmi_stability_channel_summary.csv"
    trial_summary_path = OUTPUT_DIR / "bmi_stability_trial_summary.csv"
    sample_table_path = OUTPUT_DIR / "bmi_stability_sample_table.csv"
    spike_threshold_path = OUTPUT_DIR / "bmi_stability_spike_threshold_table.csv"

    recording_summary_all.to_csv(recording_summary_path, index=False)
    channel_summary_all.to_csv(channel_summary_path, index=False)
    trial_summary_all.to_csv(trial_summary_path, index=False)
    sample_table_all.to_csv(sample_table_path, index=False)
    spike_threshold_all.to_csv(spike_threshold_path, index=False)

    print("\n" + "=" * 100)
    print("ALL BMI STABILITY OUTPUTS SAVED")
    print("=" * 100)
    print(recording_summary_path)
    print(channel_summary_path)
    print(trial_summary_path)
    print(sample_table_path)
    print(spike_threshold_path)

    print("\n" + "=" * 100)
    print("CROSS-RECORDING STABILITY SUMMARY")
    print("=" * 100)

    cols = [
        "recording_label",
        "runtime_min",
        "n_trials_with_active_samples",
        "nonzero_decoder_fraction_percent",
        "nonzero_decoder_late_minus_early_percent_points",
        "directional_command_rate_per_min",
        "max_abs_spike_threshold_change_percent",
        "max_abs_fr_change_percent",
    ]
    cols = [c for c in cols if c in recording_summary_all.columns]

    print(recording_summary_all[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n--- Thesis-friendly cross-recording interpretation ---")
    for _, row in recording_summary_all.iterrows():
        label = row["recording_label"]

        thr_change = row.get("max_abs_spike_threshold_change_percent", np.nan)
        fr_change = row.get("max_abs_fr_change_percent", np.nan)
        dec_change = row.get("nonzero_decoder_late_minus_early_percent_points", np.nan)

        parts = []

        if np.isfinite(thr_change):
            parts.append(f"maximum spike-threshold magnitude change {thr_change:.1f}%")
        else:
            parts.append("spike-threshold change unavailable")

        if np.isfinite(fr_change):
            parts.append(f"maximum EMA firing-rate change {fr_change:.1f}%")
        else:
            parts.append("firing-rate change unavailable")

        if np.isfinite(dec_change):
            parts.append(f"non-zero decoder output change {dec_change:+.1f} percentage points")
        else:
            parts.append("decoder-output change unavailable")

        print(f"{label}: " + "; ".join(parts) + ".")

    print("=" * 100 + "\n")

    return {
        "recording_summary": recording_summary_all,
        "channel_summary": channel_summary_all,
        "trial_summary": trial_summary_all,
        "sample_table": sample_table_all,
        "spike_threshold_table": spike_threshold_all,
    }


if __name__ == "__main__":
    outputs = main()