import numpy as np
import matplotlib.pyplot as plt
import h5py

# ============================================================
# --- USER SETTINGS ---
# ============================================================
BASE_PATH = r"C:\Users\rjager\Documents\MEP\Bonsai\BonsaiPythontest\Tests December 8\Results"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
file_path = f"{BASE_PATH}\\{FILE_NAME}"
COLORS = ["navy", "red", "green", "orange"]

# ============================================================
# --- LOAD DATA ---
# ============================================================
with h5py.File(file_path, "r") as h5:

    # All simulated firing rates (timesteps × channels)
    firing_rates = np.array(h5["firing_rate"])

    # Timestamps (string list)
    timestamps = [ts.decode() for ts in np.array(h5["timestamps"])]

    # Calibration data
    thr_hi = np.array(h5["calibration"]["thr_hi"])
    thr_lo = np.array(h5["calibration"]["thr_lo"])

    # Motor position logging (optional)
    if "motor_position" in h5:
        pos_times = [ts.decode() for ts in np.array(h5["motor_position"]["timestamps"])]
        positions = np.array(h5["motor_position"]["steps"])
    else:
        pos_times, positions = [], []

num_steps = firing_rates.shape[0]
num_channels = firing_rates.shape[1]

print(f"Loaded: {file_path}")
print(f"Timesteps: {num_steps}, Channels: {num_channels}")

# Convert timestamps to numeric time (seconds)
t = np.arange(num_steps)


# ============================================================
# --- PLOT 1: FIRING RATE PER CHANNEL ---
# ============================================================
plt.figure(figsize=(12, 5))

for ch in range(num_channels):
    plt.plot(t, firing_rates[:, ch], lw=1.2, color=COLORS[ch % len(COLORS)],
             label=f"Channel {ch+1}")

    # Draw thresholds
    plt.axhline(thr_hi[ch], color=COLORS[ch % len(COLORS)], linestyle='--', alpha=0.6)
    plt.axhline(thr_lo[ch], color=COLORS[ch % len(COLORS)], linestyle='--', alpha=0.6)

plt.xlabel("Timestep (call index)")
plt.ylabel("Firing rate (Hz)")
plt.title("Simulated Firing Rates per Channel with Thresholds")
plt.grid(True)
plt.legend()
plt.tight_layout()


# ============================================================
# --- PLOT 2: MOTOR POSITION OVER TIME ---
# ============================================================
if len(positions) > 0:
    plt.figure(figsize=(12, 4))
    plt.plot(positions, lw=1.5, color="black")
    plt.axhline(0, color="gray", lw=0.8)

    plt.xlabel("Motor command index")
    plt.ylabel("Stepper position (steps)")
    plt.title("Motor Position over Time")
    plt.grid(True)
    plt.tight_layout()
else:
    print("[INFO] No motor position log found in file.")


# ============================================================
# --- ESC TO CLOSE ---
# ============================================================
def on_key(event):
    if event.key == 'escape':
        plt.close('all')
        print("Closed all plots.")

for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()
