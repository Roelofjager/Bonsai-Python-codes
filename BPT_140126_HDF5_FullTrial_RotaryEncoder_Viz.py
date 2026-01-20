import numpy as np
import h5py
import matplotlib.pyplot as plt

# ============================================================
# --- USER SETTINGS ---
# ============================================================

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "ROTARY_ENCODER"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

# ============================================================
# --- LOAD DATA ---
# ============================================================

with h5py.File(FILE_PATH, "r") as h5:

    # ----------------------------
    # Meta
    # ----------------------------
    meta = h5.get("meta", None)
    control_mode = meta.attrs.get("control_mode", "UNKNOWN") if meta else "UNKNOWN"

    # ----------------------------
    # Motor group
    # ----------------------------
    motor = h5["motor"]

    # Continuous motor position (POS reports)
    pos_steps = None
    pos_times = None
    if "position_steps" in motor and "position_timestamps" in motor:
        pos_steps = np.array(motor["position_steps"])
        pos_times = np.array(
            [t.decode() for t in motor["position_timestamps"]]
        )

    # Step events (discrete)
    step_dir = None
    step_pos = None
    step_times = None
    if (
        "step_direction" in motor
        and "step_position" in motor
        and "step_timestamps" in motor
    ):
        step_dir = np.array(motor["step_direction"])
        step_pos = np.array(motor["step_position"])
        step_times = np.array(
            [t.decode() for t in motor["step_timestamps"]]
        )

# ============================================================
# --- BASIC SANITY CHECK ---
# ============================================================

print(f"[INFO] Control mode: {control_mode}")

if pos_steps is None and step_dir is None:
    raise RuntimeError("No motor position or step data found in HDF5 file.")

# Create simple integer time axes for plotting
if pos_steps is not None:
    t_pos = np.arange(len(pos_steps))
if step_dir is not None:
    t_step = np.arange(len(step_dir))

# ============================================================
# --- FIGURE 1: MOTOR POSITION OVER TIME ---
# ============================================================

if pos_steps is not None:
    plt.figure(figsize=(14, 5))
    plt.plot(t_pos, pos_steps, lw=2, color="black")
    plt.axhline(0, color="gray", lw=1)

    plt.title("Motor Position (Rotary Encoder Mode)")
    plt.xlabel("Position update index")
    plt.ylabel("Position (steps)")
    plt.grid(True)

    plt.tight_layout()

# ============================================================
# --- FIGURE 2: ENCODER STEP EVENTS ---
# ============================================================

if step_dir is not None:
    plt.figure(figsize=(14, 4))

    up_idx = np.where(step_dir > 0)[0]
    down_idx = np.where(step_dir < 0)[0]

    plt.scatter(
        up_idx,
        np.ones(len(up_idx)),
        marker="^",
        color="green",
        label="Forward step",
        zorder=3,
    )

    plt.scatter(
        down_idx,
        -np.ones(len(down_idx)),
        marker="v",
        color="red",
        label="Backward step",
        zorder=3,
    )

    plt.yticks([-1, 1], ["Backward", "Forward"])
    plt.ylim(-2, 2)

    plt.title("Encoder-Driven Step Events")
    plt.xlabel("Step event index")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

# ============================================================
# --- FIGURE 3: POSITION WITH STEP OVERLAY (MOST IMPORTANT) ---
# ============================================================

if pos_steps is not None and step_dir is not None:
    plt.figure(figsize=(15, 6))

    plt.plot(t_pos, pos_steps, lw=2, color="black", label="Motor position")

    # Overlay steps at nearest position index
    step_y = step_pos
    step_x = np.interp(
        np.arange(len(step_pos)),
        np.linspace(0, len(step_pos) - 1, len(step_pos)),
        np.linspace(0, len(pos_steps) - 1, len(pos_steps)),
    )

    plt.scatter(
        step_x[step_dir > 0],
        step_y[step_dir > 0],
        marker="^",
        color="green",
        s=50,
        label="Forward step",
        zorder=5,
    )

    plt.scatter(
        step_x[step_dir < 0],
        step_y[step_dir < 0],
        marker="v",
        color="red",
        s=50,
        label="Backward step",
        zorder=5,
    )

    plt.axhline(0, color="gray", lw=1)

    plt.title("Motor Position with Encoder Step Events")
    plt.xlabel("Position update index")
    plt.ylabel("Position (steps)")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

# ============================================================
# --- ESCAPE KEY HANDLER ---
# ============================================================

def on_key(event):
    if event.key == "escape":
        print("ESC pressed, closing all plots.")
        plt.close("all")

for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect("key_press_event", on_key)

plt.show()
