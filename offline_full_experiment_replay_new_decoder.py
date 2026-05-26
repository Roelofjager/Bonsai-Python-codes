"""
Offline full BMI experiment replay with corrected buffer reconstruction and new decoder
====================================================================================

Purpose
-------
This script replays an old BMI recording offline from the saved raw neural buffers.
It is intended for recordings where the original online code used the wrong flat
buffer reconstruction.

The script does NOT trust the logged neural values from /viz, because those were
computed online from the wrong reconstruction:
    - logged spike crossings
    - logged spike thresholds
    - logged EMA firing rates
    - logged control thresholds
    - logged decoder decisions

Instead, it reconstructs the raw neural buffers correctly and reruns the neural
processing pipeline offline.

What is replayed
----------------
1. Raw buffer reconstruction to canonical shape:
       n_buffers x samples_per_buffer x num_channels

2. Online-like neural processing:
       raw trace -> differentiated trace -> threshold crossings -> firing rate
       -> EMA firing rate -> adaptive control thresholds -> decoder votes

3. New bidirectional opponent-channel decoder:
       Channel 0 high -> positive movement vote
       Channel 0 low  -> negative movement vote
       Channel 1 high -> negative movement vote
       Channel 1 low  -> positive movement vote

   The decoder output is the mean of the votes, so it stays between -1 and +1.

4. Offline idealized stage replay during ACTIVE periods:
       corrected decision > 0 -> simulated position increases by one step
       corrected decision < 0 -> simulated position decreases by one step
       corrected decision = 0 -> no movement

Important interpretation
------------------------
This is not a true counterfactual closed-loop experiment. The animal and hardware
experienced the original online decoder during the real recording. Therefore,
this script answers:

    "Given the same recorded raw neural buffers and the same historical trial
     timing, what would the corrected offline decoder have output, and how would
     an idealized stage have moved during the recorded ACTIVE windows?"

It cannot prove what the mouse would have done if the corrected decoder had
controlled the real experiment online.

Outputs
-------
For input recording_data_X.h5, this script writes:
    recording_data_X_offline_replay_buffers.csv
    recording_data_X_offline_replay_spikes.csv
    recording_data_X_offline_replay_trials.csv
    recording_data_X_offline_replay_summary.csv
    recording_data_X_offline_replay_figure.png
    recording_data_X_offline_replay_figure.pdf
"""

from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt


# ============================================================
# USER SETTINGS
# ============================================================

FILE_PATH = Path(
    r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_260512_N1_BMI_Block1V2.h5"
)

OUTPUT_DIR = FILE_PATH.parent / "runtime_tables" / "offline_full_replay_new_decoder"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_OUTPUTS = True
SAVE_FIGURE = True
SHOW_FIGURE = True
SAVE_DPI = 600

# Correct layout for old 2D flat raw buffers.
# For new recordings saved as 3D samples x channels, this setting is ignored.
RAW_BUFFER_LAYOUT = "channels_by_samples"

# Online neural processing settings. Match these to the recording script.
THRESH_STD = 5.0
REFRACTORY_MS = 1.0
NOISE_SMOOTHING = 0.1
EMA_ALPHA = 0.25

CALIB_STEPS = 100
RECAL_WINDOW = 50
RECAL_INTERVAL = 20
DELTA_SD = 1.5

# Trial and stage replay settings.
# If the HDF5 file contains these metadata fields, they are read automatically.
POSITION_TOLERANCE_DEFAULT = 0.0
MAX_TRAVEL_DEFAULT = 15

# The original online script only computed firing rates after the REST and
# POSITIONING early returns. Therefore neural processing was effectively used
# during CALIBRATING and ACTIVE states.
NEURAL_PROCESSING_STATES = {"CALIBRATING", "CALIB", "ACTIVE"}

# Figure window selection.
# Use "first_active_with_movement" or "manual".
FIGURE_WINDOW_MODE = "first_active_with_movement"
MANUAL_START_S = 400.0
MANUAL_DURATION_S = 35.0
FIGURE_DURATION_S = 35.0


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

def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def parse_time_series(arr):
    return pd.to_datetime(read_str_array(arr), errors="coerce")


def exists(h5, path):
    return path in h5


def get_attr(meta, name, default):
    return meta.attrs[name] if name in meta.attrs else default


def clean_state_name(x):
    s = str(x)
    if s == "CALIB":
        return "CALIBRATING"
    return s


def nearest_row_before(t, df, time_col="t"):
    if df.empty or pd.isna(t):
        return None
    idx = df[time_col].searchsorted(t, side="right") - 1
    if idx < 0 or idx >= len(df):
        return None
    return df.iloc[idx]


def sign_to_cmd(x):
    if x > 0:
        return "F"
    if x < 0:
        return "B"
    return "-"


def robust_mad_thresholds(values, delta_sd):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    sd = 1.4826 * mad
    return med, sd, med + delta_sd * sd, med - delta_sd * sd


# ============================================================
# HDF5 LOADERS
# ============================================================

def load_viz_history(h5):
    """
    Load historical state and hardware information from /viz.

    Neural columns from /viz are kept only with historical_ prefixes. They are
    not used for the corrected replay.
    """
    if not exists(h5, "viz/timestamps"):
        raise ValueError("Missing /viz/timestamps. Cannot align raw buffers to trial states.")

    viz = h5["viz"]
    n = len(viz["timestamps"])

    def arr_or_nan(name):
        return viz[name][:] if name in viz else np.full(n, np.nan)

    def str_or_empty(name):
        return read_str_array(viz[name][:]) if name in viz else np.array([""] * n)

    df = pd.DataFrame({
        "t": parse_time_series(viz["timestamps"][:]),
        "trial_counter": arr_or_nan("trial_counter"),
        "trial_state": str_or_empty("trial_state"),
        "motor_pos_historical": arr_or_nan("motor_pos"),
        "target_pos_historical": arr_or_nan("target_pos"),
        "decision_historical": arr_or_nan("decision"),
        "cmd_historical": str_or_empty("cmd"),
        "awaiting_step_historical": arr_or_nan("awaiting_step"),
        "awaiting_goto_historical": arr_or_nan("awaiting_goto"),
        "lick_detected_historical": arr_or_nan("lick_detected"),
        "reward_delivered_historical": arr_or_nan("reward_delivered"),
    })

    if "ema_fr" in viz:
        ema = viz["ema_fr"][:]
        for ch in range(ema.shape[1]):
            df[f"ema_fr_historical_ch{ch}"] = ema[:, ch]

    if "thr_hi" in viz:
        thr = viz["thr_hi"][:]
        for ch in range(thr.shape[1]):
            df[f"thr_hi_historical_ch{ch}"] = thr[:, ch]

    if "thr_lo" in viz:
        thr = viz["thr_lo"][:]
        for ch in range(thr.shape[1]):
            df[f"thr_lo_historical_ch{ch}"] = thr[:, ch]

    df = df.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    df["trial_state"] = df["trial_state"].map(clean_state_name)
    df["time_s"] = (df["t"] - df["t"].iloc[0]).dt.total_seconds()
    return df


def load_raw_neural(h5):
    if not exists(h5, "neural/raw_buffers"):
        raise ValueError("Missing /neural/raw_buffers")
    if not exists(h5, "neural/raw_timestamps"):
        raise ValueError("Missing /neural/raw_timestamps")

    meta = h5["meta"]
    sample_rate = float(get_attr(meta, "sample_rate", np.nan))
    samples_per_buffer = int(get_attr(meta, "samples_per_buffer", -1))
    num_channels = int(get_attr(meta, "num_channels", -1))

    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Invalid sample_rate in metadata.")
    if samples_per_buffer <= 0:
        raise ValueError("Invalid samples_per_buffer in metadata.")
    if num_channels <= 0:
        raise ValueError("Invalid num_channels in metadata.")

    selected_channels = get_attr(meta, "selected_channels", None)
    if selected_channels is not None:
        selected_channels = np.array(selected_channels).astype(int).tolist()

    max_travel = int(get_attr(meta, "max_travel", MAX_TRAVEL_DEFAULT))
    position_tolerance = float(get_attr(meta, "position_tolerance", POSITION_TOLERANCE_DEFAULT))

    raw = h5["neural/raw_buffers"][:]
    raw_t = parse_time_series(h5["neural/raw_timestamps"][:])

    if raw.ndim == 3:
        if raw.shape[1] == samples_per_buffer and raw.shape[2] == num_channels:
            raw_canonical = raw.astype(np.float32, copy=False)
            raw_shape_note = "3d_samples_by_channels"
        elif raw.shape[1] == num_channels and raw.shape[2] == samples_per_buffer:
            raw_canonical = np.transpose(raw, (0, 2, 1)).astype(np.float32, copy=False)
            raw_shape_note = "3d_channels_by_samples_converted"
        else:
            raise ValueError(
                f"Unexpected 3D raw_buffers shape: {raw.shape}. "
                f"Expected (n, {samples_per_buffer}, {num_channels}) or "
                f"(n, {num_channels}, {samples_per_buffer})."
            )

    elif raw.ndim == 2:
        expected = samples_per_buffer * num_channels
        if raw.shape[1] != expected:
            raise ValueError(
                f"Unexpected flat raw_buffers shape: {raw.shape}. "
                f"Expected second dimension {expected}."
            )

        if RAW_BUFFER_LAYOUT == "channels_by_samples":
            raw_canonical = raw.reshape(raw.shape[0], num_channels, samples_per_buffer)
            raw_canonical = np.transpose(raw_canonical, (0, 2, 1)).astype(np.float32, copy=False)
            raw_shape_note = "flat_channels_by_samples_converted"
        elif RAW_BUFFER_LAYOUT == "samples_by_channels":
            raw_canonical = raw.reshape(raw.shape[0], samples_per_buffer, num_channels).astype(np.float32, copy=False)
            raw_shape_note = "flat_samples_by_channels_converted"
        else:
            raise ValueError(f"Unknown RAW_BUFFER_LAYOUT: {RAW_BUFFER_LAYOUT}")

    else:
        raise ValueError(f"Unexpected raw_buffers ndim: {raw.ndim}")

    n = min(len(raw_t), raw_canonical.shape[0])
    raw_canonical = raw_canonical[:n]
    raw_t = raw_t[:n]

    return {
        "raw_buffers": raw_canonical,
        "raw_timestamps": raw_t,
        "sample_rate": sample_rate,
        "samples_per_buffer": samples_per_buffer,
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "max_travel": max_travel,
        "position_tolerance": position_tolerance,
        "raw_shape_note": raw_shape_note,
    }


def load_historical_motor_table(h5, viz_history):
    if not exists(h5, "motor/step_t"):
        return pd.DataFrame()

    step_t = parse_time_series(h5["motor/step_t"][:])
    step_dir_raw = read_str_array(h5["motor/step_dir"][:]) if exists(h5, "motor/step_dir") else np.array([""] * len(step_t))
    step_pos = h5["motor/step_pos"][:] if exists(h5, "motor/step_pos") else np.full(len(step_t), np.nan)
    step_src = read_str_array(h5["motor/step_src"][:]) if exists(h5, "motor/step_src") else np.array([""] * len(step_t))

    rows = []
    for i, t in enumerate(step_t):
        row = nearest_row_before(t, viz_history, "t")
        if row is not None:
            trial_counter = row.get("trial_counter", np.nan)
            trial_state = row.get("trial_state", "")
            hist_decision = row.get("decision_historical", np.nan)
            hist_target = row.get("target_pos_historical", np.nan)
        else:
            trial_counter = np.nan
            trial_state = ""
            hist_decision = np.nan
            hist_target = np.nan

        raw_dir = step_dir_raw[i]
        if raw_dir in ["F", "1", "+1"]:
            step_dir = 1
        elif raw_dir in ["B", "-1"]:
            step_dir = -1
        else:
            try:
                step_dir = int(raw_dir)
            except Exception:
                step_dir = np.nan

        rows.append({
            "movement_index": i,
            "t": t,
            "trial_counter": trial_counter,
            "trial_state": trial_state,
            "step_dir_raw": raw_dir,
            "step_dir": step_dir,
            "step_pos": step_pos[i],
            "step_src": step_src[i],
            "target_pos_historical": hist_target,
            "decision_historical_nearest": hist_decision,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["time_s"] = (df["t"] - viz_history["t"].iloc[0]).dt.total_seconds()
    return df


# ============================================================
# NEURAL PROCESSING AND NEW DECODER
# ============================================================

def differentiate_signal(trace):
    trace = np.asarray(trace, dtype=np.float32)
    return np.diff(trace, prepend=trace[0])


def detect_spikes_offline(trace_diff, ch_idx, running_std, sample_rate):
    std_now = float(np.std(trace_diff))

    if running_std[ch_idx] == 0.0:
        running_std[ch_idx] = std_now
    else:
        running_std[ch_idx] = (
            (1.0 - NOISE_SMOOTHING) * running_std[ch_idx]
            + NOISE_SMOOTHING * std_now
        )

    thr = -THRESH_STD * running_std[ch_idx]

    crossings = np.where(
        (trace_diff[:-1] > thr) &
        (trace_diff[1:] <= thr)
    )[0]

    if crossings.size == 0:
        return np.array([], dtype=int), thr

    refractory = int(REFRACTORY_MS * sample_rate / 1000.0)
    valid = [int(crossings[0])]
    for c in crossings[1:]:
        c = int(c)
        if c - valid[-1] > refractory:
            valid.append(c)

    return np.array(valid, dtype=int), thr


def opponent_channel_votes(ema_fr, thr_hi, thr_lo):
    """
    New two-channel bidirectional opponent decoder.

    Channel 0:
        high -> +1
        low  -> -1

    Channel 1:
        high -> -1
        low  -> +1

    Additional channels are ignored by default, because their movement role is
    undefined in the current two-channel implementation.
    """
    votes = []
    num_channels = len(ema_fr)

    if num_channels >= 1:
        if ema_fr[0] >= thr_hi[0]:
            votes.append(1)
        elif ema_fr[0] <= thr_lo[0]:
            votes.append(-1)
        else:
            votes.append(0)

    if num_channels >= 2:
        if ema_fr[1] >= thr_hi[1]:
            votes.append(-1)
        elif ema_fr[1] <= thr_lo[1]:
            votes.append(1)
        else:
            votes.append(0)

    if len(votes) == 0:
        return [], 0.0

    return votes, float(np.mean(votes))


# ============================================================
# FULL OFFLINE REPLAY
# ============================================================

def replay_experiment_offline(neural, viz_history):
    raw = neural["raw_buffers"]
    raw_t = neural["raw_timestamps"]
    sample_rate = neural["sample_rate"]
    samples_per_buffer = neural["samples_per_buffer"]
    num_channels = neural["num_channels"]
    buffer_duration = samples_per_buffer / sample_rate
    max_travel = neural["max_travel"]
    position_tolerance = neural["position_tolerance"]
    selected_channels = neural["selected_channels"]

    ema_fr = np.zeros(num_channels, dtype=float)
    running_std = np.zeros(num_channels, dtype=float)
    baseline_store = [[] for _ in range(num_channels)]
    rolling_buffer = [[] for _ in range(num_channels)]
    thr_hi = np.zeros(num_channels, dtype=float)
    thr_lo = np.zeros(num_channels, dtype=float)

    processing_step_count = 0
    last_recal_step = 0

    # Offline stage replay state.
    offline_motor_pos = 0.0
    offline_target_pos = 0.0
    current_trial = None
    current_state = None
    trial_active_started = False
    offline_trial_success_reached = False
    offline_trial_success_t = pd.NaT

    buffer_rows = []
    spike_rows = []

    for b in range(raw.shape[0]):
        t = raw_t.iloc[b] if hasattr(raw_t, "iloc") else raw_t[b]
        viz_row = nearest_row_before(t, viz_history, "t")

        if viz_row is not None:
            trial_counter = viz_row.get("trial_counter", np.nan)
            trial_state = clean_state_name(viz_row.get("trial_state", ""))
            motor_pos_hist = viz_row.get("motor_pos_historical", np.nan)
            target_pos_hist = viz_row.get("target_pos_historical", np.nan)
            decision_hist = viz_row.get("decision_historical", np.nan)
            cmd_hist = viz_row.get("cmd_historical", "")
            awaiting_step_hist = viz_row.get("awaiting_step_historical", np.nan)
            awaiting_goto_hist = viz_row.get("awaiting_goto_historical", np.nan)
            lick_hist = viz_row.get("lick_detected_historical", np.nan)
            reward_hist = viz_row.get("reward_delivered_historical", np.nan)
        else:
            trial_counter = np.nan
            trial_state = ""
            motor_pos_hist = np.nan
            target_pos_hist = np.nan
            decision_hist = np.nan
            cmd_hist = ""
            awaiting_step_hist = np.nan
            awaiting_goto_hist = np.nan
            lick_hist = np.nan
            reward_hist = np.nan

        # Detect new trial or state transitions for the offline stage replay.
        if trial_counter != current_trial:
            current_trial = trial_counter
            trial_active_started = False
            offline_trial_success_reached = False
            offline_trial_success_t = pd.NaT
            if pd.notna(motor_pos_hist):
                offline_motor_pos = float(motor_pos_hist)
            if pd.notna(target_pos_hist):
                offline_target_pos = float(target_pos_hist)

        if trial_state != current_state:
            current_state = trial_state
            if trial_state == "POSITIONING":
                # Positioning is not BMI-controlled. We copy the historical
                # positioning state because the random target and G move were
                # already chosen in the real experiment.
                if pd.notna(motor_pos_hist):
                    offline_motor_pos = float(motor_pos_hist)
                if pd.notna(target_pos_hist):
                    offline_target_pos = float(target_pos_hist)
                trial_active_started = False
                offline_trial_success_reached = False
                offline_trial_success_t = pd.NaT

            elif trial_state == "ACTIVE":
                # At ACTIVE entry, start the corrected offline replay from the
                # historical stage position reached after positioning.
                if not trial_active_started:
                    if pd.notna(motor_pos_hist):
                        offline_motor_pos = float(motor_pos_hist)
                    elif pd.notna(target_pos_hist):
                        offline_motor_pos = float(target_pos_hist)
                    offline_target_pos = offline_motor_pos
                    trial_active_started = True
                    offline_trial_success_reached = abs(offline_motor_pos) <= position_tolerance
                    offline_trial_success_t = t if offline_trial_success_reached else pd.NaT

            elif trial_state in {"REST", "CALIBRATING", "CALIB"}:
                if pd.notna(motor_pos_hist):
                    offline_motor_pos = float(motor_pos_hist)
                if pd.notna(target_pos_hist):
                    offline_target_pos = float(target_pos_hist)
                trial_active_started = False

        neural_processed = trial_state in NEURAL_PROCESSING_STATES
        fr_raw = np.full(num_channels, np.nan, dtype=float)
        spike_counts = np.zeros(num_channels, dtype=int)
        spike_detection_thr = np.full(num_channels, np.nan, dtype=float)
        trace_std = np.full(num_channels, np.nan, dtype=float)

        if neural_processed:
            processing_step_count += 1

            for ch in range(num_channels):
                trace = raw[b, :, ch]
                trace_diff = differentiate_signal(trace)
                trace_std[ch] = float(np.std(trace_diff))
                spike_idx, det_thr = detect_spikes_offline(
                    trace_diff=trace_diff,
                    ch_idx=ch,
                    running_std=running_std,
                    sample_rate=sample_rate,
                )

                spike_counts[ch] = int(len(spike_idx))
                spike_detection_thr[ch] = det_thr
                fr_raw[ch] = len(spike_idx) / buffer_duration

                hardware_channel = (
                    selected_channels[ch]
                    if selected_channels is not None and ch < len(selected_channels)
                    else ch
                )

                for s in spike_idx:
                    spike_rows.append({
                        "buffer_index": b,
                        "sample_index": int(s),
                        "global_sample": int(b * samples_per_buffer + int(s)),
                        "t": t + pd.to_timedelta((int(s) + 1) / sample_rate, unit="s"),
                        "channel_index": ch,
                        "hardware_channel": hardware_channel,
                        "trial_counter": trial_counter,
                        "trial_state": trial_state,
                        "detection_threshold": det_thr,
                    })

            if processing_step_count == 1:
                ema_fr[:] = fr_raw
            else:
                ema_fr[:] = EMA_ALPHA * fr_raw + (1.0 - EMA_ALPHA) * ema_fr

            if trial_state == "CALIBRATING":
                for ch in range(num_channels):
                    baseline_store[ch].append(float(ema_fr[ch]))

                if processing_step_count == CALIB_STEPS:
                    for ch in range(num_channels):
                        _, _, hi, lo = robust_mad_thresholds(baseline_store[ch], DELTA_SD)
                        thr_hi[ch] = hi
                        thr_lo[ch] = lo
                    last_recal_step = processing_step_count

            elif trial_state == "ACTIVE":
                for ch in range(num_channels):
                    rolling_buffer[ch].append(float(ema_fr[ch]))
                    if len(rolling_buffer[ch]) > RECAL_WINDOW:
                        rolling_buffer[ch].pop(0)

                if (processing_step_count - last_recal_step) >= RECAL_INTERVAL:
                    last_recal_step = processing_step_count
                    for ch in range(num_channels):
                        buf = np.array(rolling_buffer[ch], dtype=float)
                        if buf.size > 2:
                            _, _, hi, lo = robust_mad_thresholds(buf, DELTA_SD)
                            thr_hi[ch] = hi
                            thr_lo[ch] = lo

        if neural_processed and trial_state == "ACTIVE":
            votes, decoder_output = opponent_channel_votes(ema_fr, thr_hi, thr_lo)
        else:
            votes = [0] * min(num_channels, 2)
            decoder_output = 0.0

        movement_step = 0
        if trial_state == "ACTIVE" and trial_active_started:
            if decoder_output > 0:
                movement_step = 1
            elif decoder_output < 0:
                movement_step = -1

            if movement_step != 0:
                offline_target_pos = float(np.clip(
                    offline_target_pos + movement_step,
                    -max_travel,
                    max_travel,
                ))
                # Idealized command acknowledgement: one completed step per
                # processed buffer whenever the corrected decoder is nonzero.
                offline_motor_pos = float(np.clip(
                    offline_motor_pos + movement_step,
                    -max_travel,
                    max_travel,
                ))

            if (not offline_trial_success_reached) and abs(offline_motor_pos) <= position_tolerance:
                offline_trial_success_reached = True
                offline_trial_success_t = t

        row = {
            "buffer_index": b,
            "t": t,
            "trial_counter": trial_counter,
            "trial_state": trial_state,
            "neural_processed": int(neural_processed),
            "offline_processing_step_count": processing_step_count,
            "motor_pos_historical": motor_pos_hist,
            "target_pos_historical": target_pos_hist,
            "decision_historical": decision_hist,
            "cmd_historical": cmd_hist,
            "awaiting_step_historical": awaiting_step_hist,
            "awaiting_goto_historical": awaiting_goto_hist,
            "lick_detected_historical": lick_hist,
            "reward_delivered_historical": reward_hist,
            "decoder_output_offline": decoder_output,
            "cmd_offline": sign_to_cmd(decoder_output),
            "movement_step_offline": movement_step,
            "motor_pos_offline_sim": offline_motor_pos,
            "target_pos_offline_sim": offline_target_pos,
            "offline_success_reached_in_historical_window": int(offline_trial_success_reached),
            "offline_success_t": offline_trial_success_t,
            "position_tolerance": position_tolerance,
            "buffer_duration_s": buffer_duration,
        }

        for ch in range(num_channels):
            hardware_channel = (
                selected_channels[ch]
                if selected_channels is not None and ch < len(selected_channels)
                else ch
            )
            row[f"hardware_channel_ch{ch}"] = hardware_channel
            row[f"spike_count_offline_ch{ch}"] = spike_counts[ch]
            row[f"fr_raw_offline_ch{ch}"] = fr_raw[ch]
            row[f"ema_fr_offline_ch{ch}"] = ema_fr[ch]
            row[f"spike_detection_thr_offline_ch{ch}"] = spike_detection_thr[ch]
            row[f"trace_diff_std_ch{ch}"] = trace_std[ch]
            row[f"thr_hi_offline_ch{ch}"] = thr_hi[ch]
            row[f"thr_lo_offline_ch{ch}"] = thr_lo[ch]
            if ch < len(votes):
                row[f"vote_offline_ch{ch}"] = votes[ch]
            else:
                row[f"vote_offline_ch{ch}"] = np.nan

        buffer_rows.append(row)

    buffer_df = pd.DataFrame(buffer_rows)
    spike_df = pd.DataFrame(spike_rows)

    if not buffer_df.empty:
        buffer_df["time_s"] = (buffer_df["t"] - buffer_df["t"].iloc[0]).dt.total_seconds()
        if "offline_success_t" in buffer_df:
            buffer_df["offline_success_time_s"] = (
                pd.to_datetime(buffer_df["offline_success_t"], errors="coerce") - buffer_df["t"].iloc[0]
            ).dt.total_seconds()

    if not spike_df.empty:
        spike_df["time_s"] = (spike_df["t"] - buffer_df["t"].iloc[0]).dt.total_seconds()

    return buffer_df, spike_df


# ============================================================
# TRIAL TABLES AND SUMMARY
# ============================================================

def make_offline_trial_table(buffer_df):
    if buffer_df.empty or "trial_counter" not in buffer_df:
        return pd.DataFrame()

    rows = []
    trial_ids = sorted([
        int(x) for x in pd.unique(buffer_df["trial_counter"])
        if pd.notna(x) and int(x) > 0
    ])

    for tr in trial_ids:
        sub = buffer_df[buffer_df["trial_counter"] == tr].copy()
        active = sub[sub["trial_state"] == "ACTIVE"].copy()
        if sub.empty:
            continue

        start_t = sub["t"].iloc[0]
        end_t = sub["t"].iloc[-1]
        active_start_t = active["t"].iloc[0] if not active.empty else pd.NaT
        active_end_t = active["t"].iloc[-1] if not active.empty else pd.NaT

        offline_success = False
        offline_success_t = pd.NaT
        if not active.empty:
            success_rows = active[active["offline_success_reached_in_historical_window"] == 1]
            if not success_rows.empty:
                offline_success = True
                offline_success_t = pd.to_datetime(success_rows["offline_success_t"].dropna().iloc[0])

        duration_s = (end_t - start_t).total_seconds() if pd.notna(end_t) else np.nan
        active_duration_s = (active_end_t - active_start_t).total_seconds() if pd.notna(active_end_t) and pd.notna(active_start_t) else np.nan
        offline_time_to_success_s = (offline_success_t - active_start_t).total_seconds() if offline_success and pd.notna(active_start_t) else np.nan

        if not active.empty:
            n_nonzero_dec = int(np.sum(active["decoder_output_offline"].fillna(0).to_numpy() != 0))
            n_pos_dec = int(np.sum(active["decoder_output_offline"].fillna(0).to_numpy() > 0))
            n_neg_dec = int(np.sum(active["decoder_output_offline"].fillna(0).to_numpy() < 0))
            final_offline_pos = float(active["motor_pos_offline_sim"].iloc[-1])
            active_start_pos = float(active["motor_pos_offline_sim"].iloc[0])
            final_hist_pos = float(active["motor_pos_historical"].dropna().iloc[-1]) if active["motor_pos_historical"].notna().any() else np.nan
            start_hist_pos = float(active["motor_pos_historical"].dropna().iloc[0]) if active["motor_pos_historical"].notna().any() else np.nan
        else:
            n_nonzero_dec = 0
            n_pos_dec = 0
            n_neg_dec = 0
            final_offline_pos = np.nan
            active_start_pos = np.nan
            final_hist_pos = np.nan
            start_hist_pos = np.nan

        rows.append({
            "trial_counter": tr,
            "start_t": start_t,
            "active_start_t": active_start_t,
            "end_t_historical_window": end_t,
            "duration_s_historical_window": duration_s,
            "active_duration_s_historical_window": active_duration_s,
            "active_start_pos_historical": start_hist_pos,
            "final_pos_historical": final_hist_pos,
            "active_start_pos_offline_sim": active_start_pos,
            "final_pos_offline_sim": final_offline_pos,
            "offline_success_within_historical_active_window": offline_success,
            "offline_success_t": offline_success_t,
            "offline_time_to_success_s": offline_time_to_success_s,
            "n_active_buffers": len(active),
            "n_nonzero_decoder_buffers": n_nonzero_dec,
            "n_positive_decoder_buffers": n_pos_dec,
            "n_negative_decoder_buffers": n_neg_dec,
            "n_offline_forward_steps": int(np.sum(active["movement_step_offline"].fillna(0).to_numpy() > 0)) if not active.empty else 0,
            "n_offline_backward_steps": int(np.sum(active["movement_step_offline"].fillna(0).to_numpy() < 0)) if not active.empty else 0,
        })

    return pd.DataFrame(rows)


def make_summary(buffer_df, spike_df, trial_df, neural):
    summary = {
        "file": str(FILE_PATH),
        "raw_shape_note": neural["raw_shape_note"],
        "sample_rate_hz": neural["sample_rate"],
        "samples_per_buffer": neural["samples_per_buffer"],
        "buffer_duration_s": neural["samples_per_buffer"] / neural["sample_rate"],
        "num_channels": neural["num_channels"],
        "selected_channels": ",".join(map(str, neural["selected_channels"])) if neural["selected_channels"] is not None else "",
        "decoder": "bidirectional_opponent_channel_mean_vote",
        "n_raw_buffers": len(buffer_df),
        "n_spike_crossings_offline": len(spike_df),
        "n_trials": len(trial_df),
        "n_offline_success_trials_within_historical_window": int(trial_df["offline_success_within_historical_active_window"].sum()) if not trial_df.empty else 0,
    }

    if not trial_df.empty:
        summary["offline_success_rate_percent_within_historical_window"] = (
            100 * trial_df["offline_success_within_historical_active_window"].sum() / len(trial_df)
        )
        summary["median_offline_time_to_success_s"] = float(trial_df["offline_time_to_success_s"].median())
        summary["mean_offline_time_to_success_s"] = float(trial_df["offline_time_to_success_s"].mean())
    else:
        summary["offline_success_rate_percent_within_historical_window"] = np.nan
        summary["median_offline_time_to_success_s"] = np.nan
        summary["mean_offline_time_to_success_s"] = np.nan

    if not buffer_df.empty:
        active = buffer_df[buffer_df["trial_state"] == "ACTIVE"]
        summary["n_active_buffers"] = len(active)
        if len(active):
            dec = active["decoder_output_offline"].fillna(0).to_numpy()
            summary["pct_nonzero_decoder_active_buffers"] = 100 * np.sum(dec != 0) / len(dec)
            summary["pct_positive_decoder_active_buffers"] = 100 * np.sum(dec > 0) / len(dec)
            summary["pct_negative_decoder_active_buffers"] = 100 * np.sum(dec < 0) / len(dec)
        else:
            summary["pct_nonzero_decoder_active_buffers"] = np.nan
            summary["pct_positive_decoder_active_buffers"] = np.nan
            summary["pct_negative_decoder_active_buffers"] = np.nan

    return pd.DataFrame([summary])


# ============================================================
# FIGURE
# ============================================================

def add_state_background(ax, df, start_s, end_s):
    sub = df[(df["time_s"] >= start_s) & (df["time_s"] <= end_s)].copy()
    if sub.empty:
        return
    change_id = (sub["trial_state"] != sub["trial_state"].shift()).cumsum()
    for _, g in sub.groupby(change_id):
        state = str(g["trial_state"].iloc[0])
        s = float(g["time_s"].iloc[0] - start_s)
        e = float(g["time_s"].iloc[-1] - start_s)
        if e <= s:
            e = s + 1e-6
        ax.axvspan(s, e, color=STATE_COLORS.get(state, "white"), alpha=0.18, linewidth=0, zorder=0)


def choose_figure_window(buffer_df):
    if FIGURE_WINDOW_MODE == "manual":
        return MANUAL_START_S, MANUAL_START_S + MANUAL_DURATION_S

    active = buffer_df[buffer_df["trial_state"] == "ACTIVE"].copy()
    if active.empty:
        start_s = float(buffer_df["time_s"].iloc[0])
        return start_s, start_s + FIGURE_DURATION_S

    moving = active[active["decoder_output_offline"].fillna(0) != 0]
    if not moving.empty:
        start_s = max(float(buffer_df["time_s"].min()), float(moving["time_s"].iloc[0]) - 5.0)
    else:
        start_s = max(float(buffer_df["time_s"].min()), float(active["time_s"].iloc[0]) - 5.0)

    return start_s, start_s + FIGURE_DURATION_S


def make_replay_figure(buffer_df, trial_df, output_dir, basename):
    if buffer_df.empty:
        return

    start_s, end_s = choose_figure_window(buffer_df)
    sub = buffer_df[(buffer_df["time_s"] >= start_s) & (buffer_df["time_s"] <= end_s)].copy()
    if sub.empty:
        return
    sub["plot_time_s"] = sub["time_s"] - start_s

    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(11.4, 8.0),
        sharex=True,
        gridspec_kw={"height_ratios": [1.25, 1.25, 1.05, 1.25], "hspace": 0.20},
    )

    ax_fr, ax_votes, ax_dec, ax_pos = axes

    fig.suptitle(
        "Offline replay of BMI experiment with corrected buffer reconstruction",
        x=0.11,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )

    for ax in axes:
        add_state_background(ax, buffer_df, start_s, end_s)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", color="0.86", linewidth=0.45)
        ax.grid(True, axis="x", color="0.93", linewidth=0.35)

    # A. EMA firing rates and thresholds.
    for ch in range(2):
        if f"ema_fr_offline_ch{ch}" in sub:
            ax_fr.plot(sub["plot_time_s"], sub[f"ema_fr_offline_ch{ch}"], linewidth=1.2, label=f"EMA FR ch{ch}")
            ax_fr.plot(sub["plot_time_s"], sub[f"thr_hi_offline_ch{ch}"], linestyle="--", linewidth=0.9, alpha=0.8, label=f"High threshold ch{ch}")
            ax_fr.plot(sub["plot_time_s"], sub[f"thr_lo_offline_ch{ch}"], linestyle=":", linewidth=0.9, alpha=0.8, label=f"Low threshold ch{ch}")
    ax_fr.set_ylabel("Firing rate\n(Hz)")
    ax_fr.set_title("A. Offline EMA firing rates and adaptive thresholds", loc="left")
    ax_fr.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=True)

    # B. Votes.
    for ch in range(2):
        if f"vote_offline_ch{ch}" in sub:
            ax_votes.step(sub["plot_time_s"], sub[f"vote_offline_ch{ch}"], where="post", linewidth=1.1, label=f"Vote ch{ch}")
    ax_votes.axhline(0, color="0.25", linewidth=0.7)
    ax_votes.set_yticks([-1, 0, 1])
    ax_votes.set_ylabel("Channel\nvote")
    ax_votes.set_title("B. New opponent-channel votes", loc="left")
    ax_votes.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=True)

    # C. Decoder output.
    ax_dec.step(sub["plot_time_s"], sub["decoder_output_offline"], where="post", linewidth=1.2, label="Offline decoder output")
    if "decision_historical" in sub:
        ax_dec.step(sub["plot_time_s"], sub["decision_historical"], where="post", linewidth=0.9, alpha=0.45, label="Historical logged decision")
    ax_dec.axhline(0, color="0.25", linewidth=0.7)
    ax_dec.set_ylim(-1.1, 1.1)
    ax_dec.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax_dec.set_ylabel("Decoder\noutput")
    ax_dec.set_title("C. Corrected offline decoder output", loc="left")
    ax_dec.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=True)

    # D. Simulated and historical position.
    ax_pos.plot(sub["plot_time_s"], sub["motor_pos_offline_sim"], linewidth=1.4, label="Offline simulated position")
    if "motor_pos_historical" in sub:
        ax_pos.plot(sub["plot_time_s"], sub["motor_pos_historical"], linewidth=1.0, alpha=0.55, label="Historical motor position")
    ax_pos.axhline(0, color="0.25", linewidth=0.8)
    ax_pos.set_ylabel("Stage position\n(steps)")
    ax_pos.set_xlabel("Time from selected window start (s)")
    ax_pos.set_title("D. Idealized offline stage replay compared with historical position", loc="left")
    ax_pos.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=True)

    fig.subplots_adjust(left=0.11, right=0.78, top=0.93, bottom=0.08)

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{basename}_figure.png"
    pdf_path = output_dir / f"{basename}_figure.pdf"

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
    print(f"[INFO] Loading HDF5 file:\n{FILE_PATH}")

    with h5py.File(FILE_PATH, "r") as h5:
        viz_history = load_viz_history(h5)
        neural = load_raw_neural(h5)
        historical_motor = load_historical_motor_table(h5, viz_history)

    print(f"[INFO] Raw buffer reconstruction: {neural['raw_shape_note']}")
    print(f"[INFO] Raw buffers loaded: {neural['raw_buffers'].shape}")
    print(f"[INFO] Selected channels: {neural['selected_channels']}")

    buffer_df, spike_df = replay_experiment_offline(neural, viz_history)
    trial_df = make_offline_trial_table(buffer_df)
    summary_df = make_summary(buffer_df, spike_df, trial_df, neural)

    print("\n================ OFFLINE REPLAY SUMMARY ================\n")
    print(summary_df.T)

    print("\n================ OFFLINE TRIAL TABLE HEAD ================\n")
    print(trial_df.head())

    if SAVE_OUTPUTS:
        base = FILE_PATH.stem
        buffer_path = OUTPUT_DIR / f"{base}_offline_replay_buffers.csv"
        spike_path = OUTPUT_DIR / f"{base}_offline_replay_spikes.csv"
        trial_path = OUTPUT_DIR / f"{base}_offline_replay_trials.csv"
        summary_path = OUTPUT_DIR / f"{base}_offline_replay_summary.csv"
        motor_path = OUTPUT_DIR / f"{base}_historical_motor_steps.csv"

        buffer_df.to_csv(buffer_path, index=False)
        spike_df.to_csv(spike_path, index=False)
        trial_df.to_csv(trial_path, index=False)
        summary_df.to_csv(summary_path, index=False)
        historical_motor.to_csv(motor_path, index=False)

        print("\n[INFO] Saved tables:")
        print(buffer_path)
        print(spike_path)
        print(trial_path)
        print(summary_path)
        print(motor_path)

        make_replay_figure(
            buffer_df=buffer_df,
            trial_df=trial_df,
            output_dir=OUTPUT_DIR,
            basename=base,
        )


if __name__ == "__main__":
    main()
