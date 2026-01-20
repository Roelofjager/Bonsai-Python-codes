import numpy as np
import h5py
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================
# --- USER SETTINGS ---
# ============================================================

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "ROTARY_ENCODER"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

# ============================================================
# --- LOAD HDF5 FILE ---
# ============================================================

with h5py.File(FILE_PATH, "r") as h5:

    # --- Metadata ---
    if "meta" not in h5:
        raise RuntimeError("No meta group found in HDF5 file.")

    meta = h5["meta"]
    control_mode = meta.attrs.get("control_mode", "UNKNOWN")

    print(f"[INFO] Control mode: {control_mode}")

    if control_mode != "ROTARY_ENCODER":
        print("[WARN] File is not marked as ROTARY_ENCODER mode.")

    # --- Motor group ---
    if "motor" not in h5:
        raise RuntimeError("No motor group found in HDF5 file.")

    motor = h5["motor"]

    # --- Position data ---
    has_position = (
        "position_steps" in motor
        and "position_timestamps" in motor
    )

    if has_position:
        pos_steps = np.array(motor["position_steps"], dtype=int)
        pos_times = [t.decode() for t in motor["position_timestamps"]]
    else:
        print("[WARN] No position data found.")

    # --- Step event data ---
    has_steps = (
        "step_direction" in motor
        and "step_position" in motor
        and "step_timestamps" in motor
    )

    if has_steps:
        step_dir = np.array(motor["step_direction"], dtype=int)
        step_pos = np.array(motor["step_position"], dtype=int)
        step_times = [t.decode() for t in motor["step_timestamps"]]
    else:
        print("[WARN] No STEP event data found.")

# ============================================================
# --- TIME CONVERSION ---
# ============================================================

def to_seconds(timestamps):
    """Convert ISO timestamps to seconds relative to first timestamp."""
    t0 = datetime.fromisoformat(timestamps[0])
    return np.array([
        (datetime.fromisoformat(t) - t0).total_seconds()
        for t in timestamps
    ])

if has_position:
    pos_t = to_seconds(pos_times)

if has_steps:
    step_t = to_seconds(step_times)

# ============================================================
# --- FIGURE 1: MOTOR POSITION VS TIME ---
# ============================================================

if has_position:
    plt.figure(figsize=(14, 5))
    plt.plot(pos_t, pos_steps, lw=2, color="black")
    plt.axhline(0, color="gray", lw=1)

    plt.title("Motor Position vs Time (Rotary Encoder Mode)")
    plt.xlabel("Time (s)")
    plt.ylabel("Position (steps)")
    plt.grid(True)
    plt.tight_layout()

# ============================================================
# --- FIGURE 2: STEP EVENTS ---
# ============================================================

if has_steps:
    plt.figure(figsize=(14, 4))

    fwd = step_dir > 0
    bwd = step_dir < 0

    plt.scatter(
        step_t[fwd],
        step_pos[fwd],
        marker="^",
        color="green",
        s=60,
        label="Forward step",
    )

    plt.scatter(
        step_t[bwd],
        step_pos[bwd],
        marker="v",
        color="red",
        s=60,
        label="Backward step",
    )

    plt.axhline(0, color="gray", lw=1)
    plt.title("Discrete Encoder Step Events")
    plt.xlabel("Time (s)")
    plt.ylabel("Position (steps)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

# ============================================================
# --- FIGURE 3: POSITION WITH STEP OVERLAY ---
# ============================================================

if has_position and has_steps:
    plt.figure(figsize=(15, 6))

    plt.plot(
        pos_t,
        pos_steps,
        lw=2,
        color="black",
        label="Motor position",
    )

    plt.scatter(
        step_t[fwd],
        step_pos[fwd],
        marker="^",
        color="green",
        s=70,
        label="Forward step",
    )

    plt.scatter(
        step_t[bwd],
        step_pos[bwd],
        marker="v",
        color="red",
        s=70,
        label="Backward step",
    )

    plt.axhline(0, color="gray", lw=1)
    plt.xlabel("Time (s)")
    plt.ylabel("Position (steps)")
    plt.title("Motor Position with Encoder Step Events")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

# ============================================================
# --- ESCAPE KEY HANDLER ---
# ============================================================

def on_key(event):
    if event.key == "escape":
        print("ESC pressed, closing all figures.")
        plt.close("all")

for fig_num in plt.get_fignums():
    plt.figure(fig_num).canvas.mpl_connect(
        "key_press_event", on_key
    )

plt.show()
