import numpy as np
import matplotlib.pyplot as plt
import h5py
import os

# ============================================================
# --- USER SETTINGS ---
# ============================================================
BASE_PATH = r"C:\Users\rjager\Documents\MEP\Bonsai\BonsaiPythontest\Tests December 8\Results"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
file_path = os.path.join(BASE_PATH, FILE_NAME)
COLORS = ["navy", "red", "green", "orange"]

CALIB_SECONDS = 10.0   # must match the test script


# ============================================================
# --- LOAD DATA ---
# ============================================================
with h5py.File(file_path, "r") as h5:

    firing_rates = np.array(h5["firing_rate"])
    timestamps = [ts.decode() for ts in np.array(h5["timestamps"])]

    thr_hi = np.array(h5["calibration"]["thr_hi"])
    thr_lo = np.array(h5["calibration"]["thr_lo"])

    robust_sd_history = np.array(h5["calibration"]["robust_sd_history"])

    if "motor_position" in h5:
        pos_times = [ts.decode() for ts in np.array(h5["motor_position"]["timestamps"])]
        positions = np.array(h5["motor_position"]["steps"])
    else:
        pos_times, positions = [], []

num_steps = firing_rates.shape[0]
num_channels = firing_rates.shape[1]

t = np.arange(num_steps)

print(f"Loaded: {file_path}")
print(f"Timesteps: {num_steps}, Channels: {num_channels}")


# ============================================================
# --- RECONSTRUCT BMI DECISIONS ---
# ============================================================
decisions = np.zeros(num_steps)

for i in range(num_steps):
    rates = firing_rates[i]
    votes = []

    for ch in range(num_channels):
        rate = rates[ch]

        if rate >= thr_hi[ch]:
            votes.append(1)
        elif rate <= thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    decisions[i] = np.mean(votes)

decision_labels = np.zeros(num_steps)
decision_labels[decisions > 0] = 1
decision_labels[decisions < 0] = -1


# ============================================================
# --- PLOT 1: FIRING RATE ---
# ============================================================
plt.figure(figsize=(12, 5))

# Highlight calibration region
plt.axvspan(0, int(CALIB_SECONDS), color="yellow", alpha=0.15, label="Calibration")

for ch in range(num_channels):
    plt.plot(t, firing_rates[:, ch], lw=1.2, color=COLORS[ch], label=f"Channel {ch+1}")

    plt.axhline(thr_hi[ch], linestyle='--', linewidth=1, color=COLORS[ch],
                alpha=0.7, label=f"High thr CH{ch+1}")
    plt.axhline(thr_lo[ch], linestyle='--', linewidth=1, color=COLORS[ch],
                alpha=0.7, label=f"Low thr CH{ch+1}")

# Plot SD (scaled)
if len(robust_sd_history) > 0:
    rs_full = np.interp(t, np.linspace(0, num_steps, len(robust_sd_history)), robust_sd_history)
    rs_scaled = (rs_full / np.max(rs_full)) * np.max(firing_rates)
    plt.plot(t, rs_scaled, color="purple", lw=1.2, label="Robust SD (scaled)")

plt.xlabel("Timestep")
plt.ylabel("Firing rate (Hz)")
plt.title("Smoothed Firing Rates with Thresholds and SD")
plt.legend()
plt.grid(True)
plt.tight_layout()


# ============================================================
# --- PLOT 2: MOTOR POSITION ---
# ============================================================
if len(positions) > 0:
    plt.figure(figsize=(12, 4))
    plt.plot(positions, lw=1.5, color="black")
    plt.axhline(0, color="gray", lw=0.8)
    plt.xlabel("Motor command index")
    plt.ylabel("Stepper position (steps)")
    plt.title("Motor Position Over Time")
    plt.grid(True)
    plt.tight_layout()


# ============================================================
# --- PLOT 3: DECISION TRACE ---
# ============================================================
plt.figure(figsize=(12, 4))

plt.plot(t[decision_labels == 1], decision_labels[decision_labels == 1],
         'g^', markersize=8, label="Forward (F)")

plt.plot(t[decision_labels == -1], decision_labels[decision_labels == -1],
         'rv', markersize=8, label="Backward (B)")

plt.plot(t[decision_labels == 0], decision_labels[decision_labels == 0],
         'ko', markersize=3, label="Neutral")

plt.yticks([-1, 0, +1], ["Backward", "Neutral", "Forward"])
plt.xlabel("Timestep")
plt.title("BMI Decision Trace")
plt.grid(True)
plt.legend()
plt.tight_layout()


# ============================================================
# --- ESCAPE TO CLOSE ALL ---
# ============================================================
def on_key(event):
    if event.key == 'escape':
        plt.close('all')
        print("Closed all plots.")

for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()
