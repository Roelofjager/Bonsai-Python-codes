import numpy as np
import h5py
import matplotlib.pyplot as plt

BASE_PATH = r"C:\Users\rjager\Documents\MEP\Bonsai\BonsaiPythontest\Tests December 8\Results"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
file_path = f"{BASE_PATH}\\{FILE_NAME}"

# Load data
with h5py.File(file_path, "r") as h5:
    fr = np.array(h5["firing_rate"])
    thr_hi = np.array(h5["thr_hi_hist"])
    thr_lo = np.array(h5["thr_lo_hist"])
    motor = np.array(h5["motor_position"])

timesteps = np.arange(fr.shape[0])
num_channels = fr.shape[1]

# Calibration / Recalibration parameters (must match test script)
CALIB_STEPS = 30
RECAL_INTERVAL = 20

# Detect recalibration steps
recal_steps = np.arange(CALIB_STEPS, len(timesteps), RECAL_INTERVAL)

COL = ["navy", "red"]

# ============================================================
# Plot 1: Firing Rate + Adaptive Thresholds
# ============================================================
plt.figure(figsize=(14, 7))

# Shade initial calibration
plt.axvspan(0, CALIB_STEPS, color="slategray", alpha=0.3, label="Initial Calibration")

# # Shade recalibration windows
# for rs in recal_steps:
#     plt.axvspan(rs, rs + RECAL_INTERVAL, color="slategray", alpha=0.15)

# Plot firing rate
for ch in range(num_channels):
    plt.plot(timesteps, fr[:, ch], color=COL[ch], label=f"FR CH{ch+1}")

# Plot thresholds (start AFTER calibration)
for ch in range(num_channels):
    plt.plot(timesteps[CALIB_STEPS:], thr_hi[CALIB_STEPS:, ch],
             linestyle="--", color=COL[ch], alpha=0.6, label=f"Adaptive hi CH{ch+1}")
    plt.plot(timesteps[CALIB_STEPS:], thr_lo[CALIB_STEPS:, ch],
             linestyle="--", color=COL[ch], alpha=0.6, label=f"Adaptive lo CH{ch+1}")

# Recalibration vertical lines
for i, rs in enumerate(recal_steps):
    if i == 0:
        plt.axvline(rs, color="purple", linestyle="--", alpha=0.7, label="Recalibration")
    else:
        plt.axvline(rs, color="purple", linestyle="--", alpha=0.7)

plt.title("Firing Rates with Adaptive Thresholds")
plt.xlabel("Timestep")
plt.ylabel("Firing Rate (Hz)")
plt.grid(True)
plt.legend(fontsize=9)
plt.tight_layout()


# ============================================================
# Plot 2: Decision Trace
# ============================================================
decision_trace = []

for i in range(len(fr)):
    votes = []
    for ch in range(num_channels):
        if fr[i, ch] >= thr_hi[i, ch]:
            votes.append(1)
        elif fr[i, ch] <= thr_lo[i, ch]:
            votes.append(-1)
        else:
            votes.append(0)
    dec = np.mean(votes)
    decision_trace.append(1 if dec > 0 else (-1 if dec < 0 else 0))

decision_trace = np.array(decision_trace)

plt.figure(figsize=(14, 5))

plt.scatter(np.where(decision_trace == 1)[0], np.ones(np.sum(decision_trace == 1)),
            color="green", marker="^", s=60, label="Forward")
plt.scatter(np.where(decision_trace == -1)[0], -np.ones(np.sum(decision_trace == -1)),
            color="red", marker="v", s=60, label="Backward")
plt.scatter(np.where(decision_trace == 0)[0], np.zeros(np.sum(decision_trace == 0)),
            color="black", s=20, label="Neutral")

for rs in recal_steps:
    plt.axvline(rs, color="purple", linestyle="--", alpha=0.5)

plt.yticks([-1, 0, 1], ["Backward", "Neutral", "Forward"])
plt.title("BMI Decision Trace")
plt.xlabel("Timestep")
plt.grid(True)
plt.legend()
plt.tight_layout()


# ============================================================
# Plot 3: Motor Position
# ============================================================
plt.figure(figsize=(14, 5))
plt.plot(motor, lw=1.5, color="black", label="Motor Position")
for rs in recal_steps:
    plt.axvline(rs, color="purple", linestyle="--", alpha=0.5, label="Recalibration" if rs == recal_steps[0] else None)

plt.title("Motor Position Over Time")
plt.xlabel("Command Index")
plt.ylabel("Position (steps)")
plt.grid(True)
plt.tight_layout()


# ESC handler
def on_key(event):
    if event.key == 'escape':
        plt.close('all')

for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()
