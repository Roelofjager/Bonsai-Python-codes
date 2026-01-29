# ============================================================
# Rotary Encoder Trial Visualizer
# Static Travel Limits (±MAX_TRAVEL)
# ============================================================

import numpy as np
import h5py
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================
# USER SETTINGS
# ============================================================

BASE_PATH = r"\\freenasc\WhiskerStore\Users\Roelof\Tests December 8\Results"
RECORDING_SPEC = "ROTARY_ENCODER_TRIALS"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

MAX_TRAVEL = 30
TTL_SAMPLE_RATE = 20000.0  # Hz, must match Bonsai

STATE_COLORS = {
    "REST": "whitesmoke",
    "POSITIONING": "lemonchiffon",
    "ACTIVE": "honeydew",
    "LOCK": "lightgray",
}

# ============================================================
# LOAD DATA
# ============================================================

with h5py.File(FILE_PATH, "r") as h5:

    meta = h5.get("meta", None)
    control_mode = meta.attrs.get("control_mode", "UNKNOWN") if meta else "UNKNOWN"
    print(f"[INFO] Control mode: {control_mode}")

    # -------------------------
    # MOTOR DATA
    # -------------------------
    motor = h5["motor"]

    pos = np.array(motor["pos"], dtype=int)
    pos_t_raw = [t.decode() for t in motor["pos_t"]]

    step_dir = np.array(motor["step_dir"], dtype=int)
    step_pos = np.array(motor["step_pos"], dtype=int)
    step_t_raw = [t.decode() for t in motor["step_t"]]

    # -------------------------
    # TRIAL DATA
    # -------------------------
    trial = h5["trial"]
    trial_t_raw = [t.decode() for t in trial["t"]]
    trial_state = [s.decode() for s in trial["state"]]
    trial_start_target = np.array(trial["start_target"], dtype=int)
    trial_active_target = np.array(trial["active_target"], dtype=int)

    # -------------------------
    # RAW NEURAL DATA (optional)
    # -------------------------
    has_bonsai = "bonsai" in h5 and "raw_data" in h5["bonsai"]
    if has_bonsai:
        raw_data = np.array(h5["bonsai"]["raw_data"])
        raw_t_raw = [t.decode() for t in h5["bonsai"]["raw_timestamps"]]

    # -------------------------
    # TTL DATA (lick port)
    # -------------------------
    has_ttl = "bonsai" in h5 and "ttl_data" in h5["bonsai"]
    if has_ttl:
        ttl_data = np.array(h5["bonsai"]["ttl_data"])
        ttl_t_raw = [t.decode() for t in h5["bonsai"]["ttl_timestamps"]]

# ============================================================
# TIME CONVERSION
# ============================================================

def parse_times(ts_raw):
    return [datetime.fromisoformat(t) for t in ts_raw]

t0 = min(parse_times(pos_t_raw + step_t_raw + trial_t_raw))

def to_seconds(ts_raw):
    return np.array([
        (datetime.fromisoformat(t) - t0).total_seconds()
        for t in ts_raw
    ])

pos_t = to_seconds(pos_t_raw)
step_t = to_seconds(step_t_raw)
trial_t = to_seconds(trial_t_raw)

# ============================================================
# RAW NEURAL TIME (if present)
# ============================================================

if has_bonsai:
    raw_buf_t = to_seconds(raw_t_raw)
    n_buf, n_samp, n_ch = raw_data.shape
    dt = 1.0 / TTL_SAMPLE_RATE
    raw_t = (raw_buf_t[:, None] + np.arange(n_samp)[None, :] * dt).reshape(-1)
    raw_flat = raw_data.reshape(-1, n_ch)

# ============================================================
# TTL TIME (if present)
# ============================================================

if has_ttl:
    ttl_buf_t = to_seconds(ttl_t_raw)
    n_buf, n_samp = ttl_data.shape
    dt = 1.0 / TTL_SAMPLE_RATE
    ttl_t = (ttl_buf_t[:, None] + np.arange(n_samp)[None, :] * dt).reshape(-1)
    ttl_flat = ttl_data.reshape(-1)

# ============================================================
# HELPER: SHADE TRIAL STATES
# ============================================================

def shade_trials(ax, t, states):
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

ax.set_title("Motor Position vs Time")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Position (logical steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# FIGURE 2: STEP EVENTS
# ============================================================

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

ax.set_title("Discrete Encoder Steps")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Position (logical steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# FIGURE 3: COMBINED VIEW
# ============================================================

plt.figure(figsize=(15, 6))
ax = plt.gca()

shade_trials(ax, trial_t, trial_state)

ax.step(pos_t, pos, where="post", lw=2, color="black", label="Motor position")

ax.scatter(step_t[fwd], step_pos[fwd], marker="^", color="green", s=70, label="Forward step")
ax.scatter(step_t[bwd], step_pos[bwd], marker="v", color="red", s=70, label="Backward step")

ax.axhline(0, color="gray", lw=1)
ax.axhline(+MAX_TRAVEL, color="crimson", lw=1.2, ls=":", label="Travel limit")
ax.axhline(-MAX_TRAVEL, color="crimson", lw=1.2, ls=":")

ax.plot(trial_t, trial_start_target, "--", color="steelblue", label="Start target")

if np.any(trial_active_target != 0):
    ax.plot(trial_t, trial_active_target, ":", color="darkgreen", label="Active target")

ax.set_title("Motor Position, Encoder Steps, and Trial Structure")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Position (logical steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# FIGURE 4: RAW NEURAL DATA (optional)
# ============================================================

if has_bonsai:
    plt.figure(figsize=(15, 6))
    ax = plt.gca()
    shade_trials(ax, trial_t, trial_state)

    for ch in range(n_ch):
        ax.plot(raw_t, raw_flat[:, ch], lw=0.4, label=f"Ch {ch}")

    ax.set_title("Raw Neural Data (Bonsai)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Voltage")
    ax.grid(True)
    ax.legend(ncol=2)
    plt.tight_layout()

# ============================================================
# FIGURE 5: TTL / REWARD SIGNAL
# ============================================================

if has_ttl:
    plt.figure(figsize=(15, 4))
    ax = plt.gca()

    shade_trials(ax, trial_t, trial_state)

    ax.plot(ttl_t, ttl_flat, lw=0.6, color="black", label="TTL signal")

    # Highlight rising edges
    rising = np.where(np.diff(ttl_flat.astype(int)) == 1)[0]
    ax.vlines(ttl_t[rising], ymin=np.min(ttl_flat), ymax=np.max(ttl_flat),
              color="red", alpha=0.4, label="Reward event")

    ax.set_title("TTL (Lick / Reward Signal)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTL level")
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
