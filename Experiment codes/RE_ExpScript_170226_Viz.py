# ============================================================
# Rotary Encoder Trial Visualizer (UPDATED)
# - Robust to missing optional datasets (steps, TTL, neural, debug)
# - Uses meta.ttl_high_threshold if present for TTL edge detection
# - Plots new trial latches: reward_detected, lick_detected, reward_delivered
# - Plots new debug signals if present: cmd_sent, awaiting_step
# - Marks limit hits if present: motor/limit_*
# - Marks trial end reasons if present: trial/end_*
# ============================================================

import numpy as np
import h5py
import matplotlib.pyplot as plt
from datetime import datetime
import os
from pathlib import Path

# ============================================================
# USER SETTINGS
# ============================================================
BASE_PATH = Path(os.getenv("BONSAI_RECORDINGS_PATH", "./data/recordings"))
RECORDING_SPEC = os.getenv("RECORDING_SPEC", "example_recording")  # used in file name; update for each new recording
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = BASE_PATH / FILE_NAME

MAX_TRAVEL = 30
TTL_SAMPLE_RATE = 20000.0  # Hz, must match Bonsai

STATE_COLORS = {
    "REST": "whitesmoke",
    "POSITIONING": "lemonchiffon",
    "ACTIVE": "honeydew",
    "LOCK": "lightgray",
}

# ============================================================
# TIME HELPERS
# ============================================================

def parse_times(ts_raw):
    return [datetime.fromisoformat(t) for t in ts_raw]

def to_seconds(ts_raw, t0):
    return np.array([(datetime.fromisoformat(t) - t0).total_seconds() for t in ts_raw], dtype=float)

# ============================================================
# LOAD DATA
# ============================================================

with h5py.File(FILE_PATH, "r") as h5:

    meta = h5.get("meta", None)
    control_mode = meta.attrs.get("control_mode", "UNKNOWN") if meta else "UNKNOWN"
    ttl_thr = float(meta.attrs.get("ttl_high_threshold", 0.5)) if meta else 0.5
    print(f"[INFO] Control mode: {control_mode}")
    print(f"[INFO] TTL threshold: {ttl_thr}")

    # -------------------------
    # MOTOR DATA (required: pos, pos_t)
    # -------------------------
    motor = h5.get("motor", None)
    if motor is None:
        raise KeyError("Missing required group: 'motor'")

    if "pos" not in motor or "pos_t" not in motor:
        raise KeyError("Missing required datasets: motor/pos and/or motor/pos_t")

    pos = np.array(motor["pos"], dtype=int)
    pos_t_raw = [t.decode() for t in motor["pos_t"]]

    # Steps (optional)
    has_steps = ("step_dir" in motor and "step_pos" in motor and "step_t" in motor)
    if has_steps:
        step_dir = np.array(motor["step_dir"], dtype=int)
        step_pos = np.array(motor["step_pos"], dtype=int)
        step_t_raw = [t.decode() for t in motor["step_t"]]
    else:
        step_dir = step_pos = None
        step_t_raw = []

    # Limits (optional)
    has_limits = ("limit_t" in motor and "limit_symbol" in motor)
    if has_limits:
        limit_t_raw = [t.decode() for t in motor["limit_t"]]
        limit_symbol = [s.decode() for s in motor["limit_symbol"]]
    else:
        limit_t_raw = []
        limit_symbol = []

    # -------------------------
    # TRIAL DATA (required: t, state, start_target, active_target)
    # -------------------------
    trial = h5.get("trial", None)
    if trial is None:
        raise KeyError("Missing required group: 'trial'")

    required_trial = ["t", "state", "start_target", "active_target"]
    for k in required_trial:
        if k not in trial:
            raise KeyError(f"Missing required dataset: trial/{k}")

    trial_t_raw = [t.decode() for t in trial["t"]]
    trial_state = [s.decode() for s in trial["state"]]
    trial_start_target = np.array(trial["start_target"], dtype=int)
    trial_active_target = np.array(trial["active_target"], dtype=int)

    # Trial latches (optional but expected in your updated script)
    def _get_int_trial(name, default=0):
        if name in trial:
            return np.array(trial[name], dtype=int)
        return np.full(len(trial_t_raw), default, dtype=int)

    trial_reward_detected = _get_int_trial("ttl_pulse_detected", 0)
    trial_lick_detected = _get_int_trial("lick_detected", 0)
    trial_reward_delivered = _get_int_trial("reward_delivered", 0)

    # Trial end reasons (optional)
    has_trial_end = ("end_t" in trial and "end_reason" in trial)
    if has_trial_end:
        end_t_raw = [t.decode() for t in trial["end_t"]]
        end_reason = [r.decode() for r in trial["end_reason"]]
    else:
        end_t_raw = []
        end_reason = []

    # -------------------------
    # DEBUG DATA (optional)
    # -------------------------
    debug = h5.get("debug", None)
    has_debug_cmd = debug is not None and ("cmd_t" in debug and "cmd" in debug)
    has_debug_await = debug is not None and ("await_t" in debug and "awaiting_step" in debug)

    if has_debug_cmd:
        cmd_t_raw = [t.decode() for t in debug["cmd_t"]]
        cmd_sent = [c.decode() for c in debug["cmd"]]
    else:
        cmd_t_raw = []
        cmd_sent = []

    if has_debug_await:
        await_t_raw = [t.decode() for t in debug["await_t"]]
        awaiting_step_arr = np.array(debug["awaiting_step"], dtype=int)
    else:
        await_t_raw = []
        awaiting_step_arr = None

    # -------------------------
    # RAW NEURAL DATA (optional)
    # -------------------------
    has_bonsai = "bonsai" in h5 and "raw_data" in h5["bonsai"] and "raw_timestamps" in h5["bonsai"]
    if has_bonsai:
        raw_data = np.array(h5["bonsai"]["raw_data"])
        raw_t_raw = [t.decode() for t in h5["bonsai"]["raw_timestamps"]]

    # -------------------------
    # TTL DATA (optional)
    # -------------------------
    has_ttl = "bonsai" in h5 and "ttl_data" in h5["bonsai"] and "ttl_timestamps" in h5["bonsai"]
    if has_ttl:
        ttl_data = np.array(h5["bonsai"]["ttl_data"])
        ttl_t_raw = [t.decode() for t in h5["bonsai"]["ttl_timestamps"]]

# ============================================================
# TIME CONVERSION (t0 from all available clocks)
# ============================================================

all_time_raw = []
all_time_raw += pos_t_raw
all_time_raw += trial_t_raw
all_time_raw += step_t_raw
all_time_raw += limit_t_raw
all_time_raw += end_t_raw
all_time_raw += cmd_t_raw
all_time_raw += await_t_raw
if has_bonsai:
    all_time_raw += raw_t_raw
if has_ttl:
    all_time_raw += ttl_t_raw

if len(all_time_raw) == 0:
    raise RuntimeError("No timestamps found in file.")

t0 = min(parse_times(all_time_raw))

pos_t = to_seconds(pos_t_raw, t0)
trial_t = to_seconds(trial_t_raw, t0)
step_t = to_seconds(step_t_raw, t0) if len(step_t_raw) else np.array([], dtype=float)
limit_t = to_seconds(limit_t_raw, t0) if len(limit_t_raw) else np.array([], dtype=float)
end_t = to_seconds(end_t_raw, t0) if len(end_t_raw) else np.array([], dtype=float)
cmd_t = to_seconds(cmd_t_raw, t0) if len(cmd_t_raw) else np.array([], dtype=float)
await_t = to_seconds(await_t_raw, t0) if len(await_t_raw) else np.array([], dtype=float)

# ============================================================
# RAW NEURAL TIME (if present)
# ============================================================

if has_bonsai:
    raw_buf_t = to_seconds(raw_t_raw, t0)
    n_buf, n_samp, n_ch = raw_data.shape
    dt = 1.0 / TTL_SAMPLE_RATE
    raw_t = (raw_buf_t[:, None] + np.arange(n_samp, dtype=float)[None, :] * dt).reshape(-1)
    raw_flat = raw_data.reshape(-1, n_ch)

# ============================================================
# TTL TIME (if present)
# ============================================================

if has_ttl:
    ttl_buf_t = to_seconds(ttl_t_raw, t0)
    n_buf, n_samp = ttl_data.shape
    dt = 1.0 / TTL_SAMPLE_RATE
    ttl_t = (ttl_buf_t[:, None] + np.arange(n_samp, dtype=float)[None, :] * dt).reshape(-1)
    ttl_flat = ttl_data.reshape(-1)

# ============================================================
# HELPER: SHADE TRIAL STATES
# ============================================================

def shade_trials(ax, t, states):
    if len(t) == 0 or len(states) == 0:
        return
    start = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            ax.axvspan(
                t[start], t[i],
                color=STATE_COLORS.get(states[i - 1], "white"),
                alpha=0.35, zorder=0
            )
            start = i
    ax.axvspan(
        t[start], t[-1],
        color=STATE_COLORS.get(states[-1], "white"),
        alpha=0.35, zorder=0
    )

def add_trial_end_markers(ax, end_t, end_reason):
    """
    Draw vertical lines at trial ends.
    SUCCESS* gets dashed line, TIMEOUT gets dotted line.
    """
    if end_t is None or end_reason is None:
        return
    for et, r in zip(end_t, end_reason):
        is_success = str(r).startswith("SUCCESS")
        ax.axvline(et, ls="--" if is_success else ":", lw=1.2, alpha=0.8)


def mark_trial_ends(ax):
    if len(end_t) == 0:
        return
    for tt, r in zip(end_t, end_reason):
        is_success = r.startswith("SUCCESS")
        ax.axvline(tt, ls="--" if is_success else ":", lw=1.2, alpha=0.8)
        ax.text(
            tt, 0.98, r,
            transform=ax.get_xaxis_transform(),
            rotation=90, va="top", ha="right", fontsize=8
        )


def mark_limits(ax):
    if len(limit_t) == 0:
        return
    ymin, ymax = ax.get_ylim()
    for t, sym in zip(limit_t, limit_symbol):
        ax.vlines(t, ymin=ymin, ymax=ymax, alpha=0.25)
    ax.set_ylim(ymin, ymax)

# ============================================================
# FIGURE 1: MOTOR POSITION
# ============================================================

plt.figure(figsize=(14, 5))
ax = plt.gca()

shade_trials(ax, trial_t, trial_state)

ax.step(pos_t, pos, where="post", lw=2, color="black", label="Motor position")
ax.axhline(0, color="gray", lw=1)

ax.axhline(+MAX_TRAVEL, color="crimson", lw=1.2, ls=":", label="Travel limit")
ax.axhline(-MAX_TRAVEL, color="crimson", lw=1.2, ls=":")

ax.plot(trial_t, trial_start_target, "--", color="steelblue", label="Start target")

if np.any(trial_active_target != 0):
    ax.plot(trial_t, trial_active_target, ":", color="darkgreen", label="Active target")

mark_trial_ends(ax)
mark_limits(ax)

ax.set_title("Motor Position vs Time")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Position (logical steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# FIGURE 2: STEP EVENTS (if present)
# ============================================================

if has_steps:
    plt.figure(figsize=(14, 4))
    ax = plt.gca()

    shade_trials(ax, trial_t, trial_state)

    fwd = step_dir > 0
    bwd = step_dir < 0

    ax.scatter(step_t[fwd], step_pos[fwd], marker="^", color="green", s=60, label="Forward step")
    ax.scatter(step_t[bwd], step_pos[bwd], marker="v", color="red", s=60, label="Backward step")

    ax.axhline(0, color="gray", lw=1)
    ax.axhline(+MAX_TRAVEL, color="crimson", lw=1.0, ls=":")
    ax.axhline(-MAX_TRAVEL, color="crimson", lw=1.0, ls=":")

    mark_trial_ends(ax)
    mark_limits(ax)

    ax.set_title("Discrete Encoder Steps")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (logical steps)")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# FIGURE 3: TRIAL LATCHES (reward/lick/delivered)
# ============================================================

plt.figure(figsize=(14, 3))
ax = plt.gca()

shade_trials(ax, trial_t, trial_state)

ax.plot(trial_t, trial_reward_detected, lw=1.2, label="ttl_pulse_detected")
ax.plot(trial_t, trial_lick_detected, lw=1.2, label="lick_detected")
ax.plot(trial_t, trial_reward_delivered, lw=1.2, label="reward_delivered")

ax.set_yticks([0, 1])
ax.set_ylim(-0.2, 1.2)
mark_trial_ends(ax)

ax.set_title("Trial Latches Over Time")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Latch (0/1)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# FIGURE 4: DEBUG (cmd_sent and awaiting_step) if present
# ============================================================

if has_debug_cmd or has_debug_await:
    plt.figure(figsize=(14, 4))
    ax = plt.gca()
    shade_trials(ax, trial_t, trial_state)

    # awaiting_step as a 0/1 trace
    if has_debug_await and awaiting_step_arr is not None and len(await_t) == len(awaiting_step_arr):
        ax.plot(await_t, awaiting_step_arr, lw=1.2, label="awaiting_step (0/1)")
        ax.set_yticks([0, 1])
        ax.set_ylim(-0.2, 1.2)

    # cmd_sent markers
    if has_debug_cmd and len(cmd_t) == len(cmd_sent):
        # Map command categories to y positions for readability
        # F/B are steps, "-" idle, "." pacing, "<" ">" limit, "X" serial fail
        y_map = {"F": 1.0, "B": 0.8, "-": 0.0, ".": 0.2, "<": 0.6, ">": 0.6, "X": 0.4, "W": 0.95, "W_FAIL": 0.35}
        y = np.array([y_map.get(c, 0.1) for c in cmd_sent], dtype=float)
        ax.scatter(cmd_t, y, s=10, label="cmd_sent (encoded)")

    mark_trial_ends(ax)
    ax.set_title("Debug: awaiting_step and cmd_sent")
    ax.set_xlabel("Time (s)")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# FIGURE 5: RAW NEURAL DATA (optional)
# ============================================================

if has_bonsai:
    plt.figure(figsize=(15, 6))
    ax = plt.gca()
    shade_trials(ax, trial_t, trial_state)

    for ch in range(n_ch):
        ax.plot(raw_t, raw_flat[:, ch], lw=0.4, label=f"Ch {ch}")

    mark_trial_ends(ax)

    ax.set_title("Raw Neural Data (Bonsai)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Voltage")
    ax.grid(True)
    ax.legend(ncol=2)
    plt.tight_layout()

# ============================================================
# FIGURE 6: TTL / REWARD SIGNAL (optional)
# ============================================================

if has_ttl:
    plt.figure(figsize=(15, 4))
    ax = plt.gca()

    shade_trials(ax, trial_t, trial_state)

    ax.plot(ttl_t, ttl_flat, lw=0.6, color="black", label="TTL signal")

    ttl_bin = (ttl_flat >= ttl_thr).astype(int)
    rising = np.where(np.diff(ttl_bin) == 1)[0]
    if rising.size > 0:
        ax.vlines(ttl_t[rising], ymin=np.min(ttl_flat), ymax=np.max(ttl_flat),
                  color="red", alpha=0.35, label="TTL rising edges")

    mark_trial_ends(ax)

    ax.set_title("TTL (Lick / Reward Signal)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTL level")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# FIGURE 7: COMBINED VIEW (motor position + step markers)
# ============================================================

plt.figure(figsize=(15, 6))
ax = plt.gca()

shade_trials(ax, trial_t, trial_state)

ax.step(pos_t, pos, where="post", lw=2, color="black", label="Motor position")

if has_steps:
    fwd = step_dir > 0
    bwd = step_dir < 0
    ax.scatter(step_t[fwd], step_pos[fwd], marker="^", color="green", s=70, label="Forward step")
    ax.scatter(step_t[bwd], step_pos[bwd], marker="v", color="red", s=70, label="Backward step")

ax.axhline(0, color="gray", lw=1)
ax.axhline(+MAX_TRAVEL, color="crimson", lw=1.2, ls=":", label="Travel limit")
ax.axhline(-MAX_TRAVEL, color="crimson", lw=1.2, ls=":")

ax.plot(trial_t, trial_start_target, "--", color="steelblue", label="Start target")
if np.any(trial_active_target != 0):
    ax.plot(trial_t, trial_active_target, ":", color="darkgreen", label="Active target")

mark_trial_ends(ax)
mark_limits(ax)

ax.set_title("Motor Position, Encoder Steps, and Trial Structure")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Position (logical steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()


# ============================================================
# ESCAPE HANDLER
# ============================================================

def on_key(event):
    if event.key == "escape":
        plt.close("all")

for fig_num in plt.get_fignums():
    plt.figure(fig_num).canvas.mpl_connect("key_press_event", on_key)

plt.show()
