# ============================================================
# Rotary Encoder Trial Visualizer (Discrete Encoder Compatible)
# ============================================================

import numpy as np
import h5py
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================
# USER SETTINGS
# ============================================================

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "ROTARY_ENCODER_TRIALS"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

STATE_COLORS = {
    "REST": "whitesmoke",
    "POSITIONING": "lemonchiffon",
    "ACTIVE": "honeydew",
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

    has_position = "pos" in motor and "pos_t" in motor
    has_steps = "step_dir" in motor
    has_dir_switch = "dir_switch_t" in motor

    if has_position:
        pos = np.array(motor["pos"], dtype=int)
        pos_t_raw = [t.decode() for t in motor["pos_t"]]
    else:
        print("[WARN] No position data found")

    if has_steps:
        step_dir = np.array(motor["step_dir"], dtype=int)
        step_pos = np.array(motor["step_pos"], dtype=int)
        step_t_raw = [t.decode() for t in motor["step_t"]]
    else:
        print("[WARN] No step event data found")

    if has_dir_switch:
        dir_switch_dir = np.array(motor["dir_switch_dir"], dtype=int)
        dir_switch_t_raw = [t.decode() for t in motor["dir_switch_t"]]

    # -------------------------
    # TRIAL DATA
    # -------------------------
    has_trials = "trial" in h5
    if has_trials:
        trial = h5["trial"]
        trial_t_raw = [t.decode() for t in trial["t"]]
        trial_state = [s.decode() for s in trial["state"]]
        trial_start_target = np.array(trial["start_target"], dtype=int)
        trial_active_target = np.array(trial["active_target"], dtype=int)
    else:
        print("[INFO] No trial data found")

# ============================================================
# TIME CONVERSION
# ============================================================

def to_seconds(ts):
    t0 = datetime.fromisoformat(ts[0])
    return np.array([
        (datetime.fromisoformat(t) - t0).total_seconds()
        for t in ts
    ])

if has_position:
    pos_t = to_seconds(pos_t_raw)

if has_steps:
    step_t = to_seconds(step_t_raw)

if has_dir_switch:
    dir_switch_t = to_seconds(dir_switch_t_raw)

if has_trials:
    trial_t = to_seconds(trial_t_raw)

# ============================================================
# HELPER: SHADE TRIAL STATES
# ============================================================

def shade_trials(ax, t, states):
    start = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            color = STATE_COLORS.get(states[i - 1], "white")
            ax.axvspan(t[start], t[i], color=color, alpha=0.35)
            start = i
    ax.axvspan(t[start], t[-1], color=STATE_COLORS.get(states[-1], "white"), alpha=0.35)

# ============================================================
# FIGURE 1: MOTOR POSITION
# ============================================================

if has_position:
    plt.figure(figsize=(14, 5))
    ax = plt.gca()

    if has_trials:
        shade_trials(ax, trial_t, trial_state)

    ax.step(pos_t, pos, where="post", lw=2, color="black", label="Motor position")
    ax.axhline(0, color="gray", lw=1)

    if has_trials:
        ax.plot(trial_t, trial_start_target, "--", color="steelblue", label="Start target")
        ax.plot(trial_t, trial_active_target, ":", color="darkgreen", label="Active target")

    ax.set_title("Motor Position vs Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (steps)")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# FIGURE 2: STEP EVENTS + DIRECTION SWITCHES
# ============================================================

if has_steps:
    plt.figure(figsize=(14, 4))
    ax = plt.gca()

    if has_trials:
        shade_trials(ax, trial_t, trial_state)

    fwd = step_dir > 0
    bwd = step_dir < 0

    ax.scatter(step_t[fwd], step_pos[fwd], marker="^", color="green", s=60, label="Forward step")
    ax.scatter(step_t[bwd], step_pos[bwd], marker="v", color="red", s=60, label="Backward step")

    if has_dir_switch:
        for t, d in zip(dir_switch_t, dir_switch_dir):
            ax.axvline(t, color="purple", lw=1, alpha=0.5,
                       linestyle="--", label="Direction switch" if t == dir_switch_t[0] else None)

    ax.axhline(0, color="gray", lw=1)
    ax.set_title("Discrete Encoder Events")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (steps)")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# FIGURE 3: COMBINED VIEW
# ============================================================

if has_position and has_steps:
    plt.figure(figsize=(15, 6))
    ax = plt.gca()

    if has_trials:
        shade_trials(ax, trial_t, trial_state)

    ax.step(pos_t, pos, where="post", lw=2, color="black", label="Motor position")

    ax.scatter(step_t[fwd], step_pos[fwd], marker="^", color="green", s=70, label="Forward step")
    ax.scatter(step_t[bwd], step_pos[bwd], marker="v", color="red", s=70, label="Backward step")

    if has_dir_switch:
        for t in dir_switch_t:
            ax.axvline(t, color="purple", lw=1, alpha=0.4)

    if has_trials:
        ax.plot(trial_t, trial_start_target, "--", color="steelblue", label="Start target")
        ax.plot(trial_t, trial_active_target, ":", color="darkgreen", label="Active target")

    ax.axhline(0, color="gray", lw=1)
    ax.set_title("Motor Position with Encoder Events and Trial Structure")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (steps)")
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
