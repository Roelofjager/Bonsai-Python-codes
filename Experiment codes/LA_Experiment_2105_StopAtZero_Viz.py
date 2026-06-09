import numpy as np
import matplotlib.pyplot as plt
import h5py
from datetime import datetime
import os
from pathlib import Path

# ============================================================
# --- USER SETTINGS ---
# ============================================================

BASE_PATH = Path(os.getenv("BONSAI_RECORDINGS_PATH", "./data/recordings"))
RECORDING_SPEC = os.getenv("RECORDING_SPEC", "example_recording")
FILE_PATH = BASE_PATH / f"recording_data_{RECORDING_SPEC}.h5"

SAMPLE_RATE = 20000.0  # Hz

STATE_COLORS = {
    "CALIBRATING": "lightgray",
    "CALIB": "lightgray",
    "REST": "whitesmoke",
    "POSITIONING": "lemonchiffon",
    "ACTIVE": "honeydew",
}

# ============================================================
# --- HELPERS ---
# ============================================================

def make_colors(n, cmap_name):
    cmap = plt.get_cmap(cmap_name, n)
    return [cmap(i) for i in range(n)]

def parse_iso_list(raw_list):
    out = []
    for x in raw_list:
        if isinstance(x, bytes):
            out.append(x.decode())
        else:
            out.append(str(x))
    return out

def to_seconds_from_t0(ts_raw, t0):
    return np.array(
        [(datetime.fromisoformat(t) - t0).total_seconds() for t in ts_raw],
        dtype=float
    )

def shade_trial_states(ax, t, states, band_frac=0.06, offset_frac=0.02):
    if len(t) == 0 or len(states) == 0:
        return

    ymin, ymax = ax.get_ylim()
    yr = ymax - ymin
    if yr == 0:
        return

    band_h = band_frac * yr
    band_y0 = ymin + offset_frac * yr
    band_y1 = band_y0 + band_h

    start = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            state_name = states[start]
            color = STATE_COLORS.get(state_name, "white")

            ax.axvspan(
                t[start], t[i],
                ymin=(band_y0 - ymin) / yr,
                ymax=(band_y1 - ymin) / yr,
                color=color,
                alpha=0.9
            )

            mid_t = 0.5 * (t[start] + t[i])
            ax.text(
                mid_t,
                band_y0 + 0.5 * band_h,
                state_name,
                ha="center",
                va="center",
                fontsize=8,
                color="black",
                alpha=0.9
            )

            start = i

    state_name = states[start]
    color = STATE_COLORS.get(state_name, "white")

    ax.axvspan(
        t[start], t[-1],
        ymin=(band_y0 - ymin) / yr,
        ymax=(band_y1 - ymin) / yr,
        color=color,
        alpha=0.9
    )

    mid_t = 0.5 * (t[start] + t[-1])
    ax.text(
        mid_t,
        band_y0 + 0.5 * band_h,
        state_name,
        ha="center",
        va="center",
        fontsize=8,
        color="black",
        alpha=0.9
    )

def add_trial_end_markers(ax, end_t, end_reason):
    if end_t is None or end_reason is None:
        return

    for et, r in zip(end_t, end_reason):
        is_success = str(r).startswith("SUCCESS")
        ax.axvline(et, ls="--" if is_success else ":", lw=1.2, alpha=0.8)

def reshape_raw_data(raw_data, num_channels, raw_buffer_layout="channels_by_samples"):
    """
    Return raw_data as canonical shape:

        n_buffers x n_samples x n_channels

    Supports:
    - new 3D saved data: already canonical
    - old 2D flat data: reshaped according to raw_buffer_layout
    """
    raw_data = np.asarray(raw_data)

    # New recommended format:
    # n_buffers x samples x channels
    if raw_data.ndim == 3:
        n_buf, n_samp, n_ch = raw_data.shape
        return raw_data, n_buf, n_samp, n_ch

    # Old flat format:
    # n_buffers x (samples * channels)
    if raw_data.ndim == 2:
        n_buf, flat_len = raw_data.shape
        n_ch = num_channels

        if flat_len % n_ch != 0:
            raise ValueError(
                f"Cannot reshape raw_data with shape {raw_data.shape}: "
                f"flat_len={flat_len} is not divisible by NUM_CHANNELS={n_ch}"
            )

        n_samp = flat_len // n_ch

        if raw_buffer_layout == "channels_by_samples":
            raw_data = raw_data.reshape(n_buf, n_ch, n_samp)
            raw_data = np.transpose(raw_data, (0, 2, 1)).copy()

        elif raw_buffer_layout == "samples_by_channels":
            raw_data = raw_data.reshape(n_buf, n_samp, n_ch).copy()

        else:
            raise ValueError(f"Unknown raw_buffer_layout: {raw_buffer_layout}")

        return raw_data, n_buf, n_samp, n_ch

    raise ValueError(f"Unexpected raw_data shape: {raw_data.shape}")

def make_samplewise_threshold(spike_thr, n_buf, n_samp, n_ch):
    if spike_thr is None:
        return None

    spike_thr = np.asarray(spike_thr, dtype=float)

    if spike_thr.ndim != 2:
        print(f"[WARN] Unexpected spike_threshold shape: {spike_thr.shape}")
        return None

    usable_buffers = min(spike_thr.shape[0], n_buf)

    if spike_thr.shape[1] < n_ch:
        print(
            f"[WARN] spike_threshold has only {spike_thr.shape[1]} channels, "
            f"but raw data has {n_ch} channels."
        )
        return None

    spike_thr = spike_thr[:usable_buffers, :n_ch]
    samplewise = np.repeat(spike_thr, n_samp, axis=0)

    expected_len = n_buf * n_samp

    if samplewise.shape[0] < expected_len:
        pad_len = expected_len - samplewise.shape[0]
        pad = np.full((pad_len, n_ch), np.nan)
        samplewise = np.vstack([samplewise, pad])
    elif samplewise.shape[0] > expected_len:
        samplewise = samplewise[:expected_len, :]

    return samplewise

# ============================================================
# --- LOAD DATA ---
# ============================================================

with h5py.File(FILE_PATH, "r") as h5:
    meta = h5["meta"]
    viz = h5["viz"]

    trial_state = parse_iso_list(viz["trial_state"][:])
    trial_counter = np.array(viz["trial_counter"][:], dtype=int)

    ema_fr = np.array(viz["ema_fr"][:], dtype=float)
    thr_hi = np.array(viz["thr_hi"][:], dtype=float)
    thr_lo = np.array(viz["thr_lo"][:], dtype=float)

    motor_pos = np.array(viz["motor_pos"][:], dtype=int)
    target_pos = np.array(viz["target_pos"][:], dtype=int)
    decision = np.array(viz["decision"][:], dtype=float)
    awaiting_step = np.array(viz["awaiting_step"][:], dtype=int).astype(bool)

    has_cmd = "cmd" in viz
    cmd = parse_iso_list(viz["cmd"][:]) if has_cmd else None

    has_rew = "ttl_pulse_detected" in viz
    ttl_pulse_detected = np.array(viz["ttl_pulse_detected"][:], dtype=int) if has_rew else None

    has_lick = "lick_detected" in viz
    lick_detected = np.array(viz["lick_detected"][:], dtype=int) if has_lick else None

    has_lick_time = "last_lick_time" in viz
    last_lick_time = parse_iso_list(viz["last_lick_time"][:]) if has_lick_time else None

    has_del = "reward_delivered" in viz
    reward_delivered = np.array(viz["reward_delivered"][:], dtype=int) if has_del else None

    NUM_CHANNELS = ema_fr.shape[1]
    SELECTED_CHANNELS = list(meta.attrs.get("selected_channels", list(range(NUM_CHANNELS))))
    RAW_BUFFER_LAYOUT = meta.attrs.get("raw_buffer_layout", "channels_by_samples")
    if isinstance(RAW_BUFFER_LAYOUT, bytes):
        RAW_BUFFER_LAYOUT = RAW_BUFFER_LAYOUT.decode()
    print(f"[INFO] Raw buffer layout: {RAW_BUFFER_LAYOUT}")

    has_viz_ts = "timestamps" in viz
    if has_viz_ts:
        viz_ts_raw = parse_iso_list(viz["timestamps"][:])
        t0 = datetime.fromisoformat(viz_ts_raw[0])
        t = to_seconds_from_t0(viz_ts_raw, t0)
    else:
        t0 = None
        t = np.arange(len(trial_state), dtype=float)

    has_motor_sampled = "motor" in h5 and "sampled_position" in h5["motor"]
    motor_sampled = np.array(h5["motor"]["sampled_position"][:], dtype=int) if has_motor_sampled else None

    has_trial_end = "trial" in h5 and "end_t" in h5["trial"] and "end_reason" in h5["trial"]
    if has_trial_end:
        end_t_raw = parse_iso_list(h5["trial"]["end_t"][:])
        end_reason = parse_iso_list(h5["trial"]["end_reason"][:])
        if t0 is not None:
            end_t = to_seconds_from_t0(end_t_raw, t0)
        else:
            end_t = None
            end_reason = None
    else:
        end_t = None
        end_reason = None

    has_motor_steps = "motor" in h5 and all(k in h5["motor"] for k in ["step_t", "step_dir", "step_pos"])
    if has_motor_steps:
        step_t_raw = parse_iso_list(h5["motor"]["step_t"][:])
        step_dir = parse_iso_list(h5["motor"]["step_dir"][:])
        step_pos = np.array(h5["motor"]["step_pos"][:], dtype=int)

        if t0 is not None:
            step_t = to_seconds_from_t0(step_t_raw, t0)
        else:
            t0s = datetime.fromisoformat(step_t_raw[0])
            step_t = to_seconds_from_t0(step_t_raw, t0s)
    else:
        step_t = None
        step_dir = None
        step_pos = None

    has_motor_limits = "motor" in h5 and "limit_t" in h5["motor"] and "limit_symbol" in h5["motor"]
    if has_motor_limits:
        limit_t_raw = parse_iso_list(h5["motor"]["limit_t"][:])
        limit_symbol = parse_iso_list(h5["motor"]["limit_symbol"][:])

        if t0 is not None:
            limit_t = to_seconds_from_t0(limit_t_raw, t0)
        else:
            t0l = datetime.fromisoformat(limit_t_raw[0])
            limit_t = to_seconds_from_t0(limit_t_raw, t0l)
    else:
        limit_t = None
        limit_symbol = None

    has_raw = "neural" in h5 and "raw_buffers" in h5["neural"] and "raw_timestamps" in h5["neural"]
    if has_raw:
        raw_data = np.array(h5["neural"]["raw_buffers"][:])
        raw_t_raw = parse_iso_list(h5["neural"]["raw_timestamps"][:])

    has_spike_thr = (
        "neural" in h5 and
        "spike_threshold" in h5["neural"] and
        "spike_threshold_timestamps" in h5["neural"]
    )
    if has_spike_thr:
        spike_thr = np.array(h5["neural"]["spike_threshold"][:], dtype=float)
        spike_thr_t_raw = parse_iso_list(h5["neural"]["spike_threshold_timestamps"][:])
    else:
        spike_thr = None
        spike_thr_t_raw = None

    has_logged_spikes = (
        "neural" in h5 and
        "spike_crossing_channel" in h5["neural"] and
        "spike_crossing_sample" in h5["neural"]
    )
    if has_logged_spikes:
        spike_crossing_channel = np.array(h5["neural"]["spike_crossing_channel"][:], dtype=int)
        spike_crossing_sample = np.array(h5["neural"]["spike_crossing_sample"][:], dtype=int)
    else:
        spike_crossing_channel = None
        spike_crossing_sample = None

    has_ttl = "ttl" in h5 and "data" in h5["ttl"] and "timestamps" in h5["ttl"]
    if has_ttl:
        ttl_data = np.array(h5["ttl"]["data"][:])
        ttl_t_raw = parse_iso_list(h5["ttl"]["timestamps"][:])

# ============================================================
# --- ALIGN VIZ ARRAYS TO SAME LENGTH ---
# ============================================================

viz_lengths = [
    len(t),
    len(trial_state),
    len(trial_counter),
    len(ema_fr),
    len(thr_hi),
    len(thr_lo),
    len(motor_pos),
    len(target_pos),
    len(decision),
    len(awaiting_step),
]

if cmd is not None:
    viz_lengths.append(len(cmd))
if ttl_pulse_detected is not None:
    viz_lengths.append(len(ttl_pulse_detected))
if lick_detected is not None:
    viz_lengths.append(len(lick_detected))
if reward_delivered is not None:
    viz_lengths.append(len(reward_delivered))

n_viz = min(viz_lengths)

if len(set(viz_lengths)) != 1:
    print("[WARN] Viz dataset lengths differ:")
    print(f"  t: {len(t)}")
    print(f"  trial_state: {len(trial_state)}")
    print(f"  ema_fr: {len(ema_fr)}")
    print(f"  thr_hi: {len(thr_hi)}")
    print(f"  thr_lo: {len(thr_lo)}")
    print(f"  motor_pos: {len(motor_pos)}")
    print(f"  target_pos: {len(target_pos)}")
    print(f"  decision: {len(decision)}")
    print(f"Using first {n_viz} aligned samples.")

t = t[:n_viz]
trial_state = trial_state[:n_viz]
trial_counter = trial_counter[:n_viz]
ema_fr = ema_fr[:n_viz]
thr_hi = thr_hi[:n_viz]
thr_lo = thr_lo[:n_viz]
motor_pos = motor_pos[:n_viz]
target_pos = target_pos[:n_viz]
decision = decision[:n_viz]
awaiting_step = awaiting_step[:n_viz]

if cmd is not None:
    cmd = cmd[:n_viz]
if ttl_pulse_detected is not None:
    ttl_pulse_detected = ttl_pulse_detected[:n_viz]
if lick_detected is not None:
    lick_detected = lick_detected[:n_viz]
if reward_delivered is not None:
    reward_delivered = reward_delivered[:n_viz]

COL_FR = make_colors(NUM_CHANNELS, "tab10")
COL_THR = make_colors(NUM_CHANNELS, "Set1")
WAVEFORM_COLORS = ["tab:blue", "tab:green", "tab:purple", "tab:orange", "tab:brown", "tab:pink"]

# ============================================================
# --- FIGURE 1: FIRING RATES ---
# ============================================================

plt.figure(figsize=(15, 6))
ax = plt.gca()

for ch in range(NUM_CHANNELS):
    hw = SELECTED_CHANNELS[ch] if ch < len(SELECTED_CHANNELS) else ch
    ax.plot(t[5:], ema_fr[:, ch][5:], color=COL_FR[ch], lw=1.5, label=f"EMA FR CH{hw}")
    ax.plot(t[30:], thr_hi[:, ch][30:], "--", color=COL_THR[ch], alpha=0.7, label=f"Thr Hi CH{hw}")
    ax.plot(t[30:], thr_lo[:, ch][30:], "--", color=COL_THR[ch], alpha=0.4, label=f"Thr Lo CH{hw}")

shade_trial_states(ax, t, trial_state)
ax.set_title("EMA Firing Rates with Adaptive Thresholds")
ax.set_xlabel("Time (s)" if t0 is not None else "Process call index")
ax.set_ylabel("Firing rate (Hz)")
ax.grid(True)
ax.legend()
add_trial_end_markers(ax, end_t, end_reason)
plt.tight_layout()

# ============================================================
# --- FIGURE 1B: SPIKE DETECTION THRESHOLD OVER TIME ---
# ============================================================

if has_spike_thr and spike_thr is not None:
    spike_thr = np.asarray(spike_thr, dtype=float)

    if spike_thr_t_raw is not None and len(spike_thr_t_raw) > 0:
        t0_spk = datetime.fromisoformat(spike_thr_t_raw[0])
        spike_thr_t = np.array(
            [(datetime.fromisoformat(x) - t0_spk).total_seconds() for x in spike_thr_t_raw],
            dtype=float
        )
    else:
        spike_thr_t = np.arange(spike_thr.shape[0], dtype=float)

    n_thr = min(len(spike_thr_t), spike_thr.shape[0])
    spike_thr_t = spike_thr_t[:n_thr]
    spike_thr_plot = spike_thr[:n_thr]

    plt.figure(figsize=(15, 5))
    ax = plt.gca()

    for ch in range(min(NUM_CHANNELS, spike_thr_plot.shape[1])):
        hw = SELECTED_CHANNELS[ch] if ch < len(SELECTED_CHANNELS) else ch
        ax.plot(
            spike_thr_t,
            spike_thr_plot[:, ch],
            lw=1.2,
            label=f"Spike detection threshold CH{hw}"
        )

    ax.axhline(0, color="black", lw=1)
    ax.set_title("Spike Detection Threshold Over Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Differentiated-signal threshold")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# --- FIGURE 2: DECISION TRACE ---
# ============================================================

plt.figure(figsize=(15, 4))
ax = plt.gca()

ax.scatter(t[decision > 0], np.ones(np.sum(decision > 0)),
           color="green", marker="^", label="Forward")
ax.scatter(t[decision < 0], -np.ones(np.sum(decision < 0)),
           color="red", marker="v", label="Backward")
ax.scatter(t[decision == 0], np.zeros(np.sum(decision == 0)),
           color="black", s=15, label="Neutral")

shade_trial_states(ax, t, trial_state)
ax.set_yticks([-1, 0, 1])
ax.set_yticklabels(["Backward", "Neutral", "Forward"])
ax.set_title("BMI Decision Trace")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 3: MOTOR POSITION + TARGET ---
# ============================================================

plt.figure(figsize=(15, 5))
ax = plt.gca()

ax.plot(t, motor_pos, lw=2, color="black", label="Motor position (viz)")
ax.plot(t, target_pos, "--", lw=1.5, color="steelblue", label="Target position")

if motor_sampled is not None and len(motor_sampled) == len(t):
    ax.plot(t, motor_sampled, lw=1.0, color="gray", alpha=0.6, label="Motor sampled_position")

await_idx = np.where(awaiting_step)[0]
if await_idx.size:
    ax.scatter(t[await_idx], motor_pos[await_idx], s=10, color="orange", label="Awaiting step")

if step_t is not None and step_pos is not None and step_dir is not None:
    fwd = np.array([d == "F" for d in step_dir], dtype=bool)
    bwd = np.array([d == "B" for d in step_dir], dtype=bool)
    ax.scatter(step_t[fwd], step_pos[fwd], marker="^", s=40, color="green", label="Accepted step F")
    ax.scatter(step_t[bwd], step_pos[bwd], marker="v", s=40, color="red", label="Accepted step B")

if limit_t is not None:
    ymin, ymax = ax.get_ylim()
    for lt, sym in zip(limit_t, limit_symbol):
        ax.vlines(lt, ymin=ymin, ymax=ymax, alpha=0.2)
    ax.set_ylim(ymin, ymax)

add_trial_end_markers(ax, end_t, end_reason)
shade_trial_states(ax, t, trial_state)
ax.axhline(0, color="gray", lw=1)
ax.set_title("Motor Position and Target")
ax.set_xlabel("Time (s)" if t0 is not None else "Process call index")
ax.set_ylabel("Position (steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 4: TRIAL LATCHES + CMD ---
# ============================================================

need_latch_fig = (
    (ttl_pulse_detected is not None) or
    (lick_detected is not None) or
    (reward_delivered is not None) or
    has_cmd
)

if need_latch_fig:
    plt.figure(figsize=(15, 4))
    ax = plt.gca()

    lanes = []
    if ttl_pulse_detected is not None:
        lanes.append(("ttl_pulse_detected", ttl_pulse_detected))
    if lick_detected is not None:
        lanes.append(("lick_detected", lick_detected))
    if reward_delivered is not None:
        lanes.append(("reward_delivered", reward_delivered))

    lane_height = 1.0
    lane_gap = 0.6

    y_ticks = []
    y_ticklabels = []

    for i, (name, sig) in enumerate(lanes):
        base = i * (lane_height + lane_gap)
        y = base + (sig.astype(float) * lane_height)
        ax.step(t, y, where="post", lw=1.6, label=name)

        y_ticks.append(base + lane_height * 0.5)
        y_ticklabels.append(name)

    if has_cmd and cmd is not None and len(cmd) == len(t):
        cmd_base = -0.9
        y_map = {
            "F": 0.6,
            "B": 0.4,
            "-": 0.0,
            ".": 0.1,
            "X": 0.2,
            "<": 0.3,
            ">": 0.3,
        }
        y_cmd = np.array([cmd_base + y_map.get(c, 0.05) for c in cmd], dtype=float)
        ax.scatter(t, y_cmd, s=10, label="cmd (encoded)")

        y_ticks.insert(0, cmd_base + 0.3)
        y_ticklabels.insert(0, "cmd")

    shade_trial_states(ax, t, trial_state)
    add_trial_end_markers(ax, end_t, end_reason)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_ticklabels)
    ax.set_title("Latches and Command Stream (lanes)")
    ax.set_xlabel("Time (s)" if t0 is not None else "Process call index")
    ax.grid(True)
    ax.legend(loc="upper right")
    plt.tight_layout()

# ============================================================
# --- FIGURE 5: RAW + DIFFERENTIATED NEURAL DATA PER CHANNEL ---
# ============================================================

if has_raw:
    t0_raw = datetime.fromisoformat(raw_t_raw[0])
    raw_buf_t = np.array(
        [(datetime.fromisoformat(x) - t0_raw).total_seconds() for x in raw_t_raw],
        dtype=float
    )

    raw_data, n_buf, n_samp, n_ch = reshape_raw_data(
        raw_data,
        NUM_CHANNELS,
        raw_buffer_layout=RAW_BUFFER_LAYOUT
    )

    usable_buf = min(len(raw_buf_t), n_buf)

    if len(raw_buf_t) != n_buf:
        print(
            f"[WARN] raw_timestamps ({len(raw_buf_t)}) and raw_buffers ({n_buf}) differ. "
            f"Using first {usable_buf} matched buffers."
        )

    raw_data = raw_data[:usable_buf]
    raw_buf_t = raw_buf_t[:usable_buf]
    n_buf = usable_buf

    dt = 1.0 / SAMPLE_RATE

    raw_time = (
        raw_buf_t[:, None]
        + np.arange(n_samp, dtype=float)[None, :] * dt
    ).ravel()

    raw_flat = raw_data.reshape(-1, n_ch)

    spike_thr_samplewise = make_samplewise_threshold(
        spike_thr=spike_thr,
        n_buf=n_buf,
        n_samp=n_samp,
        n_ch=n_ch
    )

    if has_logged_spikes:
        print("[INFO] Using logged acquisition spike crossings.")
    else:
        print("[WARN] No logged spike crossings found. Visualizer will reconstruct crossings.")

    for ch in range(n_ch):
        hw = SELECTED_CHANNELS[ch] if ch < len(SELECTED_CHANNELS) else ch
        wf_col = WAVEFORM_COLORS[ch % len(WAVEFORM_COLORS)]

        plt.figure(figsize=(16, 4))
        ax = plt.gca()

        ax.plot(
            raw_time,
            raw_flat[:, ch],
            lw=0.4,
            color=wf_col,
            label=f"Raw CH{hw}"
        )

        ax.set_title(f"Raw Neural Data - CH{hw}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Voltage")
        ax.grid(True)
        ax.legend()
        plt.tight_layout()

        trace_diff = np.diff(raw_flat[:, ch], prepend=raw_flat[0, ch])

        if spike_thr_samplewise is not None:
            thr_trace = spike_thr_samplewise[:, ch]
            thr_for_marker = thr_trace
        else:
            print(
                f"[WARN] No logged spike threshold found for CH{hw}. "
                f"Falling back to visualizer-only threshold."
            )
            diff_std = np.std(trace_diff)
            fallback_thr = -2.0 * diff_std
            thr_trace = np.full_like(trace_diff, fallback_thr, dtype=float)
            thr_for_marker = thr_trace

        if has_logged_spikes:
            crossings = spike_crossing_sample[spike_crossing_channel == ch]
            crossings = crossings[(crossings >= 0) & (crossings < len(raw_time))]
        else:
            valid_thr = np.isfinite(thr_trace)
            crossings = np.where(
                valid_thr[:-1] &
                (trace_diff[:-1] > thr_trace[:-1]) &
                (trace_diff[1:] <= thr_trace[1:])
            )[0]

        plt.figure(figsize=(16, 4))
        ax = plt.gca()

        ax.plot(
            raw_time,
            trace_diff,
            lw=0.5,
            color=wf_col,
            label=f"Differentiated signal CH{hw}"
        )

        ax.step(
            raw_time,
            thr_trace,
            where="post",
            ls="--",
            lw=1.2,
            color="red",
            label="Logged spike threshold" if spike_thr_samplewise is not None else "Fallback threshold"
        )

        if crossings.size:
            marker_y = thr_for_marker[crossings] - 0.15 * np.abs(thr_for_marker[crossings])

            ax.scatter(
                raw_time[crossings],
                marker_y,
                marker="|",
                s=120,
                color="black",
                linewidths=1.5,
                label="Logged spike crossings" if has_logged_spikes else "Reconstructed spike crossings",
                zorder=5
            )

        ax.set_title(f"Differentiated Neural Data + Spike Threshold - CH{hw}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("dV")
        ax.grid(True)
        ax.legend()
        plt.tight_layout()

# ============================================================
# --- FIGURE 6: TTL ---
# ============================================================

if has_ttl:
    t0_ttl = datetime.fromisoformat(ttl_t_raw[0])
    ttl_buf_t = np.array(
        [(datetime.fromisoformat(x) - t0_ttl).total_seconds() for x in ttl_t_raw],
        dtype=float
    )

    dt = 1.0 / SAMPLE_RATE
    ttl_time = (
        ttl_buf_t[:, None]
        + np.arange(ttl_data.shape[1], dtype=float)[None, :] * dt
    ).ravel()

    ttl_flat = ttl_data.reshape(-1)

    plt.figure(figsize=(16, 3))
    ax = plt.gca()

    thr = float(meta.attrs.get("ttl_high_threshold", 0.5))
    ax.plot(ttl_time, ttl_flat, color="black", lw=0.6)
    ax.axhline(thr, color="red", ls="--", lw=1)

    ttl_bin = (ttl_flat >= thr).astype(int)
    rising = np.where(np.diff(ttl_bin) == 1)[0]

    if rising.size:
        ax.vlines(
            ttl_time[rising],
            ymin=np.min(ttl_flat),
            ymax=np.max(ttl_flat),
            color="red",
            alpha=0.25
        )

    ax.set_ylim(np.min(ttl_flat) - 0.1, np.max(ttl_flat) + 0.1)
    ax.set_title("TTL Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTL level")
    ax.grid(True)
    plt.tight_layout()

# ============================================================
# --- ESC HANDLER ---
# ============================================================

def on_key(event):
    if event.key == "escape":
        plt.close("all")

for fig in plt.get_fignums():
    plt.figure(fig).canvas.mpl_connect("key_press_event", on_key)

plt.show()