import numpy as np
import matplotlib.pyplot as plt
import h5py

file_path = ""   # FILL IN YOUR .h5 FILE

COLORS = ["navy", "red"]

# =====================================================
# LOAD
# =====================================================
with h5py.File(file_path, "r") as h5:

    fr = np.array(h5["firing_rate"])
    thr_hi = np.array(h5["threshold_history"]["thr_hi"])
    thr_lo = np.array(h5["threshold_history"]["thr_lo"])

    timestamps = [ts.decode() for ts in np.array(h5["timestamps"])]

    motor_steps = None
    if "motor_position" in h5:
        motor_steps = np.array(h5["motor_position"]["steps"])

T, C = fr.shape
t = np.arange(T)

# Find update points
updates = np.where(np.any(thr_hi[1:] != thr_hi[:-1], axis=1))[0] + 1


# =====================================================
# PLOT 1 — FIRING RATES + THRESHOLDS
# =====================================================
plt.figure(figsize=(14,7))

for ch in range(C):
    plt.plot(t, fr[:, ch], lw=1.4, color=COLORS[ch], label=f"FR CH{ch+1}")

    plt.plot(t, thr_hi[:, ch], linestyle="--", lw=1.2,
             color=COLORS[ch], alpha=0.7, label=f"Adaptive hi CH{ch+1}")

    plt.plot(t, thr_lo[:, ch], linestyle="--", lw=1.2,
             color=COLORS[ch], alpha=0.7, label=f"Adaptive lo CH{ch+1}")

for u in updates:
    plt.axvline(u, color="purple", linestyle="--", alpha=0.3)

plt.title("Firing Rates with Adaptive Thresholds")
plt.xlabel("Timestep")
plt.ylabel("Firing Rate (Hz)")
plt.grid(True)
plt.legend(fontsize=8)
plt.tight_layout()


# =====================================================
# PLOT 2 — DECISION TRACE
# =====================================================
decision_trace = np.zeros(T)

for i in range(T):
    votes = []
    for ch in range(C):
        if fr[i, ch] >= thr_hi[i, ch]: votes.append(1)
        elif fr[i, ch] <= thr_lo[i, ch]: votes.append(-1)
        else: votes.append(0)
    m = np.mean(votes)
    decision_trace[i] = 1 if m > 0 else (-1 if m < 0 else 0)

plt.figure(figsize=(14,5))
plt.scatter(np.where(decision_trace==1)[0], np.ones(np.sum(decision_trace==1)),
            color="green", label="Forward")
plt.scatter(np.where(decision_trace==-1)[0], -np.ones(np.sum(decision_trace==-1)),
            color="red", label="Backward")
plt.scatter(np.where(decision_trace==0)[0], np.zeros(np.sum(decision_trace==0)),
            color="black", label="Neutral", s=20)

for u in updates:
    plt.axvline(u, color="purple", linestyle="--", alpha=0.3)

plt.yticks([-1,0,1], ["Backward","Neutral","Forward"])
plt.title("BMI Decision Trace")
plt.grid(True)
plt.legend()
plt.tight_layout()


# =====================================================
# PLOT 3 — MOTOR POSITION
# =====================================================
if motor_steps is not None:
    plt.figure(figsize=(14,5))
    plt.plot(motor_steps, lw=1.5, color="black")
    plt.title("Motor Position Over Time")
    plt.xlabel("Timestep")
    plt.ylabel("Position (steps)")
    plt.grid(True)

    for u in updates:
        plt.axvline(u, color="purple", linestyle="--", alpha=0.3)

    plt.tight_layout()


plt.show()
