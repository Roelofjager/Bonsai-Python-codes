# ============================================================
# Rotary Encoder Visualizer
# ============================================================

import numpy as np
import h5py
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================
# USER SETTINGS
# ============================================================

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "ROTARY_ENCODER"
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

    # -------------------------
    # Metadata
    # -------------------------
    meta = h5.get("meta", None)
    control_mode = meta.attrs.get("control_mode", "UNKNOWN") if meta else "UNKNOWN"

    print(f"[INFO] Control mode: {control_mode}")

    if control_mode != "ROTARY_ENCODER":
        print("[WARN] File not marked as ROTARY_ENCODER mode")

    # -------------------------
    # Motor data
    # -------------------------
    if "motor" not in h5:
        raise RuntimeError("No 'motor' group found in HDF5 file")

    motor = h5["motor"]

    # Position trace (discrete, stepwise)
    if "position_steps" in motor and "position_timestamps" in motor:
        pos_steps = np.array(motor["position_steps"], dtype=int)
        pos_times = [t.decode() for t in motor["position_timestamps"]]
        has_position = True
    else:
        has_position = False
        print("[WARN] No position trace found")

    # Step events
    if (
        "step_direction" in motor
        and "step_position" in motor
        and "step_timestamps" in motor
    ):
        step_dir = np.array(motor["step_direction"], dtype=int)
        step_pos = np.array(motor["step_position"], dtype=int)
        step_times = [t.decode() for t in motor["step_timestamps"]]
        has_steps = True
    else:
        has_steps = False
        print("[WARN] No step event data found")

    # -------------------------
    # Trial data (optional)
    # -------------------------
    if "trial" in h5:
        trial_grp = h5["trial"]
        trial_times = [t.decode() for t in trial_grp["timestamps"]]
        trial_state = [s.decode() for s in trial_grp["state"]]
        trial_pos = np.array(trial_grp["position"], dtype=int)
        trial_target = np.array(trial_grp["target"], dtype=int)
        has_trials = True
    else:
        has_trials = False
        print("[INFO] No trial structure found")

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
    pos_t = to_seconds(pos_times)

if has_steps:
    step_t = to_seconds(step_times)

if has_trials:
    trial_t = to_seconds(trial_times)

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
    color = STATE_COLORS.get(states[-1], "white")
    ax.axvspan(t[start], t[-1], color=color, alpha=0.35)

# ============================================================
# FIGURE 1: MOTOR POSITION VS TIME
# ============================================================

if has_position:
    plt.figure(figsize=(14, 5))
    ax = plt.gca()

    if has_trials:
        shade_trials(ax, trial_t, trial_state)

    ax.step(pos_t, pos_steps, where="post", lw=2, color="black", label="Motor position")
    ax.axhline(0, color="gray", lw=1)

    if has_trials:
        ax.plot(trial_t, trial_target, "--", color="steelblue", label="Target")

    ax.set_title("Motor Position vs Time (Rotary Encoder Mode)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (steps)")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# FIGURE 2: ENCODER STEP EVENTS
# ============================================================

if has_steps:
    plt.figure(figsize=(14, 4))
    ax = plt.gca()

    if has_trials:
        shade_trials(ax, trial_t, trial_state)

    fwd = step_dir > 0
    bwd = step_dir < 0

    ax.scatter(step_t[fwd], step_pos[fwd],
               marker="^", color="green", s=60, label="Forward step")

    ax.scatter(step_t[bwd], step_pos[bwd],
               marker="v", color="red", s=60, label="Backward step")

    ax.axhline(0, color="gray", lw=1)

    ax.set_title("Discrete Encoder Step Events")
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

    ax.step(pos_t, pos_steps, where="post",
            lw=2, color="black", label="Motor position")

    ax.scatter(step_t[fwd], step_pos[fwd],
               marker="^", color="green", s=70, label="Forward step")

    ax.scatter(step_t[bwd], step_pos[bwd],
               marker="v", color="red", s=70, label="Backward step")

    if has_trials:
        ax.plot(trial_t, trial_target, "--",
                color="steelblue", label="Target")

    ax.axhline(0, color="gray", lw=1)
    ax.set_title("Motor Position with Encoder Step Events")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (steps)")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# ESCAPE KEY HANDLER
# ============================================================

def on_key(event):
    if event.key == "escape":
        print("ESC pressed, closing all figures.")
        plt.close("all")

for fig_num in plt.get_fignums():
    plt.figure(fig_num).canvas.mpl_connect("key_press_event", on_key)

plt.show()
