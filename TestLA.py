import numpy as np
import matplotlib.pyplot as plt
import h5py
import matplotlib.cm as cm
from datetime import datetime

# ============================================================
# --- USER SETTINGS ---
# ============================================================

BASE_PATH = r"\\freenasc\WhiskerStore\Users\Roelof\Tests December 8\Results"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

SAMPLE_RATE = 20000.0  # Hz (used for raw buffer unpacking)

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
    cmap = cm.get_cmap(cmap_name, n)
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
    return np.array([(datetime.fromisoformat(t) - t0).total_seconds() for t in ts_raw], dtype=float)

def shade_trial_states(ax, t, states, band_h=0.06, y0=0.02, min_label_s=2.0, alpha=1.0):
    """
    Thin rug inside the axes (y in axes-fraction), just above x-axis,
    with single-letter labels (C/R/P/A).

    band_h:      rug height in axes fraction
    y0:          rug bottom in axes fraction
    min_label_s: minimum segment duration before labeling
    alpha:       rug opacity
    """
    if len(t) == 0 or len(states) == 0:
        return

    def abbrev(s: str) -> str:
        s = str(s)
        return s[0].upper() if s else "?"

    trans = ax.get_xaxis_transform()  # x in data, y in axes coords

    start = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            state = states[start]
            color = STATE_COLORS.get(state, "white")

            ax.fill_between(
                [t[start], t[i]],
                [y0, y0],
                [y0 + band_h, y0 + band_h],
                transform=trans,
                color=color,
                alpha=alpha,
                linewidth=0,
                zorder=0,
                clip_on=False,
            )

            seg_len = float(t[i] - t[start])
            if seg_len >= min_label_s:
                mid_t = 0.5 * (t[start] + t[i])
                ax.text(
                    mid_t,
                    y0 + 0.5 * band_h,
                    abbrev(state),
                    transform=trans,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black",
                    alpha=0.9,
                    zorder=1,
                    clip_on=False,
                )

            start = i

    # Final segment
    state = states[start]
    color = STATE_COLORS.get(state, "white")

    ax.fill_between(
        [t[start], t[-1]],
        [y0, y0],
        [y0 + band_h, y0 + band_h],
        transform=trans,
        color=color,
        alpha=alpha,
        linewidth=0,
        zorder=0,
        clip_on=False,
    )

    seg_len = float(t[-1] - t[start])
    if seg_len >= min_label_s:
        mid_t = 0.5 * (t[start] + t[-1])
        ax.text(
            mid_t,
            y0 + 0.5 * band_h,
            abbrev(state),
            transform=trans,
            ha="center",
            va="center",
            fontsize=9,
            color="black",
            alpha=0.9,
            zorder=1,
            clip_on=False,
        )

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

    ttl_pulse_detected = np.array(viz["ttl_pulse_detected"][:], dtype=int) if "ttl_pulse_detected" in viz else None
    lick_detected = np.array(viz["lick_detected"][:], dtype=int) if "lick_detected" in viz else None
    reward_delivered = np.array(viz["reward_delivered"][:], dtype=int) if "reward_delivered" in viz else None

    NUM_CHANNELS = ema_fr.shape[1]
    SELECTED_CHANNELS = list(meta.attrs.get("selected_channels", list(range(NUM_CHANNELS))))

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

    # Robust motor step loading
    step_t = None
    step_dir = None
    step_pos = None

    has_motor_steps = ("motor" in h5 and
                    "step_t" in h5["motor"] and
                    "step_dir" in h5["motor"] and
                    "step_pos" in h5["motor"])

    if has_motor_steps:
        step_t_raw = parse_iso_list(h5["motor"]["step_t"][:])
        step_dir_raw = parse_iso_list(h5["motor"]["step_dir"][:])
        step_pos = np.array(h5["motor"]["step_pos"][:], dtype=int)

        # Clean direction tokens aggressively
        step_dir = []
        for d in step_dir_raw:
            d = str(d).strip()
            # Accept "F", "B", "STEP:F", "DIR:F", etc.
            if ":" in d:
                d = d.split(":")[-1].strip()
            step_dir.append(d)

        # Time base aligned to viz t0 if available
        if t0 is not None:
            step_t = to_seconds_from_t0(step_t_raw, t0)
        else:
            t0s = datetime.fromisoformat(step_t_raw[0])
            step_t = to_seconds_from_t0(step_t_raw, t0s)

        # Final sanity: if lengths mismatch, disable to avoid silent weirdness
        if not (len(step_t) == len(step_dir) == len(step_pos)):
            print("[WARN] motor step arrays length mismatch:",
                len(step_t), len(step_dir), len(step_pos))
            step_t = None
            step_dir = None
            step_pos = None
    else:
        print("[INFO] No motor step datasets found: motor/step_t, motor/step_dir, motor/step_pos")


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

    has_ttl = "ttl" in h5 and "data" in h5["ttl"] and "timestamps" in h5["ttl"]
    if has_ttl:
        ttl_data = np.array(h5["ttl"]["data"][:])
        ttl_t_raw = parse_iso_list(h5["ttl"]["timestamps"][:])

COL_FR = make_colors(NUM_CHANNELS, "tab10")
COL_THR = make_colors(NUM_CHANNELS, "Set1")

# ============================================================
# --- FIGURE 1: FIRING RATES ---
# ============================================================

plt.figure(figsize=(15, 6))
ax = plt.gca()

for ch in range(NUM_CHANNELS):
    hw = SELECTED_CHANNELS[ch] if ch < len(SELECTED_CHANNELS) else ch
    ax.plot(t[5:], ema_fr[:, ch][5:], lw=1.5, label=f"EMA FR CH{hw}")
    ax.plot(t[30:], thr_hi[:, ch][30:], "--", alpha=0.7, label=f"Thr Hi CH{hw}")
    ax.plot(t[30:], thr_lo[:, ch][30:], "--", alpha=0.4, label=f"Thr Lo CH{hw}")

shade_trial_states(ax, t, trial_state, y0=0.02, band_h=0.06, alpha=1.0, min_label_s=2.0)

ax.set_title("EMA Firing Rates with Adaptive Thresholds")
ax.set_xlabel("Time (s)" if t0 is not None else "Process call index")
ax.set_ylabel("Firing rate (Hz)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 2: DECISION TRACE (markers lifted) ---
# ============================================================

plt.figure(figsize=(15, 4))
ax = plt.gca()

Y_FWD = 0.8
Y_NEU = 0.0
Y_BWD = -0.8

ax.scatter(t[decision > 0], np.full(np.sum(decision > 0), Y_FWD), marker="^", label="Forward", color="tab:green")
ax.scatter(t[decision < 0], np.full(np.sum(decision < 0), Y_BWD), marker="v", label="Backward", color="tab:red")
ax.scatter(t[decision == 0], np.full(np.sum(decision == 0), Y_NEU), s=15, label="Neutral", color = "grey")

shade_trial_states(ax, t, trial_state, y0=0.02, band_h=0.06, alpha=1.0, min_label_s=2.0)

ax.set_yticks([Y_BWD, Y_NEU, Y_FWD])
ax.set_yticklabels(["Backward", "Neutral", "Forward"])
ax.set_title("BMI Decision Trace")
ax.grid(True)
ax.set_ybound(Y_BWD - 0.4, Y_FWD + 0.4)
ax.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 3: MOTOR POSITION + TARGET (+ markers robust) ---
# ============================================================

plt.figure(figsize=(15, 5))
ax = plt.gca()

# Main traces
ax.plot(t, motor_pos, lw=2.2, label="Motor position (viz)", zorder=2)
ax.plot(t, target_pos, "--", lw=1.6, label="Target position", zorder=1)

# Optional sampled position trace
if motor_sampled is not None and len(motor_sampled) == len(t):
    ax.plot(t, motor_sampled, lw=1.0, alpha=0.6, label="Motor sampled_position", zorder=1)

# Awaiting-step markers (if any)
PLOT_AWAIT = False  # set True to plot awaiting_step markers (can be noisy)
if PLOT_AWAIT and awaiting_step is not None and np.any(awaiting_step):
     await_idx = np.where(awaiting_step)[0]
     ax.scatter(
        t[await_idx],
        motor_pos[await_idx] + 0.35,
        s=28,
        marker="o",
        label=f"Awaiting step",
        zorder=6,
        linewidths=0.6,
        color="orange",
        )


# Accepted steps (if present in file)
if step_t is not None and step_pos is not None and step_dir is not None and len(step_t) > 0:
    step_t_arr = np.asarray(step_t, dtype=float)
    step_pos_arr = np.asarray(step_pos, dtype=float)

    # Normalize direction tokens
    step_dir_norm = []
    for d in step_dir:
        s = str(d).strip().upper()
        if ":" in s:
            s = s.split(":")[-1].strip()   # handles "STEP:F", "DIR:B", etc.
        step_dir_norm.append(s)
    step_dir_arr = np.array(step_dir_norm, dtype=object)

    # Filter to plotted range
    inrange = (step_t_arr >= t[0]) & (step_t_arr <= t[-1])
    step_t_in = step_t_arr[inrange]
    step_pos_in = step_pos_arr[inrange]
    step_dir_in = step_dir_arr[inrange]

    # Sort by time
    order = np.argsort(step_t_in)
    step_t_in = step_t_in[order]
    step_pos_in = step_pos_in[order]
    step_dir_in = step_dir_in[order]

    # Put markers on the motor trace for perfect alignment
    motor_y_at_steps = np.interp(step_t_in, t, motor_pos)

    # Direction decode: support F/B and +/-1
    fwd = np.array([(d.startswith("F") or d == "1" or d == "+1") for d in step_dir_in], dtype=bool)
    bwd = np.array([(d.startswith("B") or d == "-1") for d in step_dir_in], dtype=bool)

    if np.any(fwd):
        ax.scatter(
            step_t_in[fwd],
            motor_y_at_steps[fwd] + 0.6,
            marker="^",
            s=50,
            label=f"Accepted step F",
            zorder=10,
            linewidths=0.8,
            color = "tab:green",
        )

    if np.any(bwd):
        ax.scatter(
            step_t_in[bwd],
            motor_y_at_steps[bwd] - 0.6,
            marker="v",
            s=50,
            label=f"Accepted step B",
            zorder=10,
            linewidths=0.8,
            color = "tab:red",
        )
else:
    print("[INFO] No accepted-step data to plot (step_t/step_dir/step_pos missing or empty)")

# Limit markers if available
if limit_t is not None:
    ymin, ymax = ax.get_ylim()
    for lt in limit_t:
        ax.vlines(lt, ymin=ymin, ymax=ymax, alpha=0.2, zorder=0)
    ax.set_ylim(ymin, ymax)

# Rug (trial state shading)
shade_trial_states(ax, t, trial_state, y0=0.02, band_h=0.06, alpha=1.0, min_label_s=2.0)

ax.axhline(0, lw=1)
ax.set_title("Motor Position and Target")
ax.set_xlabel("Time (s)" if t0 is not None else "Process call index")
ax.set_ylabel("Position (steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 4: LATCHES ONLY (lanes lifted; no CMD here) ---
# ============================================================

need_latch_fig = (ttl_pulse_detected is not None) or (lick_detected is not None) or (reward_delivered is not None)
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

    # Lift lanes to leave space for rug (which lives in axes-fraction near bottom)
    LANE_Y_OFFSET = 0.8

    y_ticks = []
    y_ticklabels = []
    for i, (name, sig) in enumerate(lanes):
        base = LANE_Y_OFFSET + i * (lane_height + lane_gap)
        y = base + (sig.astype(float) * lane_height)
        ax.step(t, y, where="post", lw=1.8, label=name)
        y_ticks.append(base + lane_height * 0.5)
        y_ticklabels.append(name)

    shade_trial_states(ax, t, trial_state, y0=0.02, band_h=0.06, alpha=1.0, min_label_s=2.0)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_ticklabels)
    ax.set_title("Latches (lanes)")
    ax.set_xlabel("Time (s)" if t0 is not None else "Process call index")
    ax.grid(True)
    ax.legend(loc="upper right")

    # Tight y-lims so lanes are prominent but rug has room
    top = LANE_Y_OFFSET + (len(lanes) - 1) * (lane_height + lane_gap) + lane_height + 0.5
    ax.set_ybound(-0.2, top)

    plt.tight_layout()

# ============================================================
# --- FIGURE 5: CMD ONLY (separate plot, colored + height mapping) ---
# ============================================================

if has_cmd and cmd is not None and len(cmd) == len(t):
    plt.figure(figsize=(15, 4))
    ax = plt.gca()

    # Height mapping (explicit, interpretable)
    y_map = {
        "-": 0.0,   # idle
        ".": 0.2,   # waiting/pacing
        "B": 0.6,   # backward sent
        "F": 0.8,   # forward sent
        "X": 1.0,   # send failed
        "<": 0.4,   # if you ever use these
        ">": 0.4,
    }

    # Group-by-token for a clean legend (and different colors)
    token_order = ["-", ".", "B", "F", "X", "<", ">"]
    token_colors = {tok: plt.cm.tab10(i) for i, tok in enumerate(token_order)}

    y = np.array([y_map.get(c, 0.1) for c in cmd], dtype=float)

    for tok in token_order:
        idx = np.array([c == tok for c in cmd], dtype=bool)
        if np.any(idx):
            ax.scatter(
                t[idx],
                y[idx],
                s=12,
                color=token_colors[tok],
                label=f"{tok} -> {y_map[tok]:.1f}" if tok in y_map else tok,
            )

    shade_trial_states(ax, t, trial_state, y0=0.02, band_h=0.06, alpha=1.0, min_label_s=2.0)

    ax.set_title("Command Stream")
    ax.set_xlabel("Time (s)" if t0 is not None else "Process call index")
    ax.set_ylabel("cmd code (see legend)")

    # Keep y ticks readable
    ytoks = [tok for tok in token_order if tok in y_map]
    ax.set_yticks([y_map[tok] for tok in ytoks])
    ax.set_yticklabels(ytoks)
    ax.set_ybound(-0.2, 1.2)

    ax.grid(True)
    ax.legend(loc="upper right")
    plt.tight_layout()

# ============================================================
# --- FIGURE 6: RAW NEURAL DATA (optional) ---
# ============================================================

if has_raw:
    t0_raw = datetime.fromisoformat(raw_t_raw[0])
    raw_buf_t = np.array([(datetime.fromisoformat(x) - t0_raw).total_seconds() for x in raw_t_raw], dtype=float)

    n_buf, n_samp, n_ch = raw_data.shape
    dt = 1.0 / SAMPLE_RATE

    raw_time = (raw_buf_t[:, None] + np.arange(n_samp, dtype=float)[None, :] * dt).ravel()
    raw_flat = raw_data.reshape(-1, n_ch)

    plt.figure(figsize=(16, 7))
    ax = plt.gca()

    offset = 0.0
    spacing = np.nanstd(raw_flat) * 5.0 if np.nanstd(raw_flat) > 0 else 1.0

    for ch in range(n_ch):
        ax.plot(raw_time, raw_flat[:, ch] + offset, lw=0.4, label=f"Neural ch {ch}")
        offset += spacing

    ax.set_title("Raw Neural Data")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Voltage (offset per channel)")
    ax.grid(True)
    ax.legend(ncol=2)
    plt.tight_layout()

# ============================================================
# --- FIGURE 7: TTL (optional) ---
# ============================================================

if has_ttl:
    t0_ttl = datetime.fromisoformat(ttl_t_raw[0])
    ttl_buf_t = np.array([(datetime.fromisoformat(x) - t0_ttl).total_seconds() for x in ttl_t_raw], dtype=float)

    dt = 1.0 / SAMPLE_RATE
    ttl_time = (ttl_buf_t[:, None] + np.arange(ttl_data.shape[1], dtype=float)[None, :] * dt).ravel()
    ttl_flat = ttl_data.reshape(-1)

    plt.figure(figsize=(16, 3))
    ax = plt.gca()

    thr = float(meta.attrs.get("ttl_high_threshold", 0.5))
    ax.plot(ttl_time, ttl_flat, lw=0.6, label="TTL signal", alpha=0.8)
    ax.axhline(thr, ls="--", lw=1, label=f"High threshold ({thr})")

    ttl_bin = (ttl_flat >= thr).astype(int)
    rising = np.where(np.diff(ttl_bin) == 1)[0]
    if rising.size:
        ax.vlines(
            ttl_time[rising],
            ymin=np.min(ttl_flat),
            ymax=np.max(ttl_flat),
            alpha=0.25,
            color="red",
            label="Detected TTL rising edge",
        )

    ax.set_ylim(np.min(ttl_flat) - 0.1, np.max(ttl_flat) + 0.1)
    ax.set_title("TTL Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTL level")
    ax.legend()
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
