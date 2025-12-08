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

    # Simulated firing rates (timepoints × channels)
    firing_rates = np.array(h5["firing_rate"])

    # Timestamps (string list)
    timestamps = [ts.decode() for ts in np.array(h5["timestamps"])]

    # Calibration thresholds
    thr_hi = np.array(h5["calibration"]["thr_hi"])
    thr_lo = np.array(h5["calibration"]["thr_lo"])

    # Motor position logging, if present
    if "motor_position" in h5:
        pos_times = [ts.decode() for ts in np.array(h5["motor_position"]["timestamps"])]
        positions = np.array(h5["motor_position"]["steps"])
    else:
        pos_times, positions = [], []

num_steps = firing_rates.shape[0]
num_channels = firing_rates.shape[1]

print(f"Loaded: {file_path}")
print(f"Timesteps: {num_steps}, Channels: {num_channels}")

# Numerical time axis (one entry per process_data call)
t = np.arange(num_steps)


# ============================================================
# --- RECONSTRUCT BMI DECISIONS ---
# ============================================================
# decision per timestep:
#   +1 → forward
#   -1 → backward
#    0 → neutral

decisions = np.zeros(num_steps)

for i in range(num_steps):
    votes = []
    for ch in range(num_channels):
        fr = firing_rates[i, ch]

        if fr >= thr_hi[ch]:
            votes.append(1)
        elif fr <= thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    decisions[i] = np.mean(votes)

# Convert decisions into labels for plotting
decision_labels = np.zeros(num_steps)
decision_labels[decisions > 0] = 1      # forward
decision_labels[decisions < 0] = -1     # backward


# ============================================================
# --- PLOT 1: FIRING RATES WITH THRESHOLDS ---
# ============================================================
plt.figure(figsize=(12, 5))

for ch in range(num_channels):
    plt.plot(t, firing_rates[:, ch], lw=1.2, color=COLORS[ch % len(COLORS)],
             label=f"Channel {ch+1}")

    # Thresholds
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
# --- PLOT 3: DECISION (F/B/Neutral) OVER TIME ---
# ============================================================
plt.figure(figsize=(12, 4))

# Use discrete markers for clarity
plt.plot(t[decision_labels == 1],  decision_labels[decision_labels == 1],
         'g^', markersize=8, label="Forward decision (F)")

plt.plot(t[decision_labels == -1], decision_labels[decision_labels == -1],
         'rv', markersize=8, label="Backward decision (B)")

plt.plot(t[decision_labels == 0],  decision_labels[decision_labels == 0],
         'ko', markersize=3, label="Neutral")

plt.yticks([-1, 0, +1], ["Backward", "Neutral", "Forward"])
plt.xlabel("Timestep (call index)")
plt.title("BMI Decision Trace Over Time")
plt.grid(True)
plt.legend()
plt.tight_layout()


# ============================================================
# --- ESC TO CLOSE ALL FIGURES ---
# ============================================================
def on_key(event):
    if event.key == 'escape':
        plt.close('all')
        print("Closed all plots.")

for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()