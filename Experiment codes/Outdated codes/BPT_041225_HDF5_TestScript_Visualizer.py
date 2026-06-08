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
# ============================================================
COL_FR = ["navy", "red"]
COL_THR = ["dodgerblue", "orangered"]
CALIB_COLOR = "slategray"

CALIB_STEPS = 30        # Should match test script
RECAL_INTERVAL = 20     # Should match test script

# ============================================================
# --- LOAD DATA ---
# ============================================================
with h5py.File(file_path, "r") as h5:
    fr = np.array(h5["firing_rate"])
    thr_hi = np.array(h5["thr_hi_hist"])      # shape (T, C)
    thr_lo = np.array(h5["thr_lo_hist"])
    motor_pos = np.array(h5["motor_position"])
    timestamps = [ts.decode() for ts in h5["timestamps"]]

T, C = fr.shape
t = np.arange(T)

# Determine recalibration events
recal_steps = np.arange(CALIB_STEPS, T, RECAL_INTERVAL)
recal_steps = recal_steps[recal_steps < T]


# ============================================================
# --- FIGURE 1: FIRING RATES + THRESHOLDS ---
# ============================================================
plt.figure(figsize=(14, 7))

# Initial calibration shading
plt.axvspan(0, CALIB_STEPS, color=CALIB_COLOR, alpha=0.3, label="Initial Calibration")

# Plot firing rates
for ch in range(C):
    plt.plot(t, fr[:, ch], lw=1.5, color=COL_FR[ch], label=f"FR CH{ch+1}")

# Plot thresholds **only AFTER calibration**
for ch in range(C):
    plt.plot(t[CALIB_STEPS:], thr_hi[CALIB_STEPS:, ch],
             linestyle="--", color=COL_THR[ch], alpha=0.7,
             label=f"Hi Thr CH{ch+1}")

    plt.plot(t[CALIB_STEPS:], thr_lo[CALIB_STEPS:, ch],
             linestyle="--", color=COL_THR[ch], alpha=0.4,
             label=f"Lo Thr CH{ch+1}")

# Mark recalibration lines
for rs in recal_steps:
    plt.axvline(rs, color="purple", linestyle="--", alpha=0.2)

# Fake line for legend
plt.plot([], [], color="purple", linestyle="--", label="Recalibration event")

plt.title("Firing Rates with Adaptive Thresholds")
plt.xlabel("Timestep")
plt.ylabel("Firing Rate (Hz)")
plt.grid(True)
plt.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 2: DECISION TRACE ---
# ============================================================
# Compute decision from thresholds
decision = np.zeros(T)

for i in range(T):
    vote = []
    for ch in range(C):
        if fr[i, ch] >= thr_hi[i, ch]:
            vote.append(1)
        elif fr[i, ch] <= thr_lo[i, ch]:
            vote.append(-1)
        else:
            vote.append(0)
    m = np.mean(vote)
    decision[i] = 1 if m > 0 else (-1 if m < 0 else 0)

plt.figure(figsize=(14, 5))

plt.scatter(np.where(decision == 1)[0], np.ones(np.sum(decision == 1)),
            color="green", marker="^", label="Forward")

plt.scatter(np.where(decision == -1)[0], -np.ones(np.sum(decision == -1)),
            color="red", marker="v", label="Backward")

plt.scatter(np.where(decision == 0)[0], np.zeros(np.sum(decision == 0)),
            color="black", s=20, label="Neutral")

# Recalibration lines + legend handle
for rs in recal_steps:
    plt.axvline(rs, color="purple", linestyle="--", alpha=0.2)

plt.plot([], [], color="purple", linestyle="--", label="Recalibration event")

plt.yticks([-1, 0, 1], ["Backward", "Neutral", "Forward"])
plt.title("BMI Decision Trace")
plt.xlabel("Timestep")
plt.grid(True)
plt.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 3: MOTOR POSITION ---
# ============================================================
plt.figure(figsize=(14, 5))
plt.plot(t, motor_pos, lw=2, color="black", label="Motor Position")

# Motor travel safety limits
plt.axhline(30, color="darkred", linestyle="--", lw=1.5, label="Max travel limit")
plt.axhline(-30, color="darkred", linestyle="--", lw=1.5)

plt.axhline(0, color="gray", lw=1)

# Recalibration lines
for rs in recal_steps:
    plt.axvline(rs, color="purple", linestyle="--", alpha=0.2)

plt.plot([], [], color="purple", linestyle="--", label="Recalibration event")

plt.title("Motor Position Over Time")
plt.xlabel("Timestep")
plt.ylabel("Position (steps)")
plt.grid(True)
plt.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 4: Combined Activity + Thresholds + BMI Decisions
# ============================================================

fig, ax = plt.subplots(figsize=(15, 8))

# --- Calibration shading ---
ax.axvspan(0, CALIB_STEPS, color=CALIB_COLOR, alpha=0.3, label="Initial Calibration")

# --- Plot firing rates ---
for ch in range(C):
    ax.plot(t, fr[:, ch], lw=1.5, color=COL_FR[ch], label=f"FR CH{ch+1}")

# --- Plot thresholds (only after calibration) ---
for ch in range(C):
    ax.plot(
        t[CALIB_STEPS:], thr_hi[CALIB_STEPS:, ch],
        linestyle="--", color=COL_THR[ch], alpha=0.7,
        label=f"Hi Thr CH{ch+1}"
    )
    ax.plot(
        t[CALIB_STEPS:], thr_lo[CALIB_STEPS:, ch],
        linestyle="--", color=COL_THR[ch], alpha=0.4,
        label=f"Lo Thr CH{ch+1}"
    )

# --- Recalibration vertical lines ---
for rs in recal_steps:
    ax.axvline(rs, color="purple", linestyle="--", alpha=0.2)

# Legend handle for recalibration
ax.plot([], [], color="purple", linestyle="--", label="Recalibration event")

# ============================================================
# --- BMI DECISION STRIP 
# ============================================================

ax2 = ax.twinx()
ax2.set_ylim(-5, 40)
ax2.set_yticks([-3, -2, -1])
ax2.set_yticklabels(["Backward", "Neutral", "Forward"])

BACKWARD_Y = -3
NEUTRAL_Y  = -2
FORWARD_Y  = -1
# Forward decisions
ax2.scatter(
    np.where(decision == 1)[0],
    np.full(np.sum(decision == 1), FORWARD_Y),
    color="green", marker="^", s=15, label="Forward"
)

# Backward decisions
ax2.scatter(
    np.where(decision == -1)[0],
    np.full(np.sum(decision == -1), BACKWARD_Y),
    color="red", marker="v", s=15, label="Backward"
)

# Neutral decisions
ax2.scatter(
    np.where(decision == 0)[0],
    np.full(np.sum(decision == 0), NEUTRAL_Y),
    color="black", s=10, label="Neutral"
)

# --- Labels and grid ---
ax.set_title("Neural Activity + Adaptive Thresholds + BMI Decisions")
ax.set_xlabel("Timestep")
ax.set_ylabel("Firing Rate (Hz)")
ax.grid(True)

# --- merge legends ---
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(
    h1 + h2, l1 + l2,
    ncol=5,                       # number of columns
    loc="upper center",           # place legend above plot
    fontsize=9
)

plt.tight_layout()



# ============================================================
# --- ESCAPE KEY HANDLER ---
# ============================================================
def on_key(event):
    if event.key == 'escape':
        print("ESC pressed — closing all plots.")
        plt.close('all')

for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()


