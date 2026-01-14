import numpy as np
import h5py
import matplotlib.pyplot as plt

# ============================================================
# --- USER SETTINGS ---
# ============================================================

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "ENCODER_MODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

# ============================================================
# --- LOAD DATA ---
# ============================================================

with h5py.File(FILE_PATH, "r") as h5:

    # ---- Sampled motor position (per process_data call) ----
    motor_grp = h5["motor"]
    motor_pos = np.array(motor_grp["sampled_position"])
    t_sampled = np.arange(len(motor_pos))

    # ---- Motor events ----
    evt = h5["motor_events"]

    kind = np.array([k.decode() for k in evt["kind"]])
    direction = np.array(evt["dir"])
    position_evt = np.array(evt["pos"])
    src = np.array([s.decode() for s in evt["src"]])
    t_evt = np.array(evt["t_perf_s"])

# ============================================================
# --- FILTER EVENTS ---
# ============================================================

is_step = kind == "STEP"
step_dir = direction[is_step]
step_pos = position_evt[is_step]
step_t = t_evt[is_step]
step_src = src[is_step]

# Only encoder-driven steps (for safety)
enc_mask = step_src == "ENC"
step_dir = step_dir[enc_mask]
step_pos = step_pos[enc_mask]
step_t = step_t[enc_mask]

# ============================================================
# --- FIGURE 1: MOTOR POSITION ---
# ============================================================

plt.figure(figsize=(14, 5))
plt.plot(t_sampled, motor_pos, lw=2, color="black")
plt.axhline(0, color="gray", lw=1)

plt.title("Motor Position (Rotary Encoder Mode)")
plt.xlabel("Process call index")
plt.ylabel("Position (steps)")
plt.grid(True)

plt.tight_layout()

# ============================================================
# --- FIGURE 2: STEP EVENT RASTER ---
# ============================================================

plt.figure(figsize=(14, 4))

up_idx = np.where(step_dir > 0)[0]
down_idx = np.where(step_dir < 0)[0]

plt.scatter(up_idx, np.ones(len(up_idx)),
            marker="^", color="green", label="Forward step")

plt.scatter(down_idx, -np.ones(len(down_idx)),
            marker="v", color="red", label="Backward step")

plt.yticks([-1, 1], ["Backward", "Forward"])
plt.ylim(-2, 2)

plt.title("Encoder-Driven Step Events")
plt.xlabel("Step event index")
plt.grid(True)
plt.legend()

plt.tight_layout()

# ============================================================
# --- ESC KEY HANDLER ---
# ============================================================

def on_key(event):
    if event.key == "escape":
        print("ESC pressed, closing all plots.")
        plt.close("all")

for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect("key_press_event", on_key)

plt.show()
