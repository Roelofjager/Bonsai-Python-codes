import numpy as np
import matplotlib.pyplot as plt
import h5py
import matplotlib.cm as cm

# ============================================================
# --- USER SETTINGS ---
# ============================================================

BASE_PATH = r"\\freenasc\WhiskerStore\Users\Roelof\Tests December 8\Results"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

# COL_FR = ["navy", "red"]
# COL_THR = ["dodgerblue", "orangered"]

STATE_COLORS = {
    "CALIBRATING": "lightgray",
    "REST": "whitesmoke",
    "POSITIONING": "lemonchiffon",
    "ACTIVE": "honeydew",
}

# ============================================================
# --- LOAD DATA ---
# ============================================================

with h5py.File(FILE_PATH, "r") as h5:
    viz = h5["viz"]
    meta = h5["meta"]

    SELECTED_CHANNELS = list(meta.attrs["selected_channels"])
    NUM_CHANNELS = int(meta.attrs["num_channels"])

    ema_fr = np.array(viz["ema_fr"])            # (T, C)
    thr_hi = np.array(viz["thr_hi"])
    thr_lo = np.array(viz["thr_lo"])

    motor_pos = np.array(viz["motor_pos"])
    target_pos = np.array(viz["target_pos"])
    decision = np.array(viz["decision"])
    awaiting_step = np.array(viz["awaiting_step"], dtype=bool)

    trial_state = [s.decode() for s in viz["trial_state"]]
    trial_counter = np.array(viz["trial_counter"])

T, C = ema_fr.shape
t = np.arange(T)

def make_colors(n, cmap_name):
    cmap = cm.get_cmap(cmap_name, n)
    return [cmap(i) for i in range(n)]

COL_FR = make_colors(SELECTED_CHANNELS.__len__(), "tab10")
COL_THR = make_colors(SELECTED_CHANNELS.__len__(), "Set1")

# ============================================================
# --- HELPER: SHADE TRIAL STATES ---
# ============================================================

def shade_trial_states(ax):
    start = 0
    for i in range(1, T):
        if trial_state[i] != trial_state[i - 1]:
            color = STATE_COLORS.get(trial_state[i - 1], "white")
            ax.axvspan(start, i, color=color, alpha=0.3)
            start = i
    color = STATE_COLORS.get(trial_state[-1], "white")
    ax.axvspan(start, T, color=color, alpha=0.3)


# ============================================================
# --- FIGURE 1: FIRING RATES + THRESHOLDS ---
# ============================================================

plt.figure(figsize=(15, 7))
ax = plt.gca()

shade_trial_states(ax)

for ch in range(C):
    hw_ch = SELECTED_CHANNELS[ch]
    ax.plot(t, ema_fr[:, ch], lw=1.5, color=COL_FR[ch], label=f"EMA FR CH{hw_ch}")
    ax.plot(t, thr_hi[:, ch], "--", color=COL_THR[ch], alpha=0.7, label=f"Hi Thr CH{hw_ch}")
    ax.plot(t, thr_lo[:, ch], "--", color=COL_THR[ch], alpha=0.4, label=f"Lo Thr CH{hw_ch}")

ax.set_title("EMA Firing Rates with Adaptive Thresholds")
ax.set_xlabel("Process call index")
ax.set_ylabel("Firing rate (Hz)")
ax.grid(True)
ax.legend()
plt.tight_layout()


# ============================================================
# --- FIGURE 2: DECISION TRACE ---
# ============================================================

plt.figure(figsize=(15, 4))
ax = plt.gca()

shade_trial_states(ax)

ax.scatter(np.where(decision > 0)[0], np.ones(np.sum(decision > 0)),
           color="green", marker="^", label="Forward")

ax.scatter(np.where(decision < 0)[0], -np.ones(np.sum(decision < 0)),
           color="red", marker="v", label="Backward")

ax.scatter(np.where(decision == 0)[0], np.zeros(np.sum(decision == 0)),
           color="black", s=20, label="Neutral")

ax.set_yticks([-1, 0, 1])
ax.set_yticklabels(["Backward", "Neutral", "Forward"])
ax.set_title("BMI Decision Trace")
ax.set_xlabel("Process call index")
ax.grid(True)
ax.legend()
plt.tight_layout()


# ============================================================
# --- FIGURE 3: MOTOR POSITION ---
# ============================================================

plt.figure(figsize=(15, 5))
ax = plt.gca()

shade_trial_states(ax)

ax.plot(t, motor_pos, lw=2, color="black", label="Motor position")
ax.plot(t, target_pos, "--", lw=1.5, color="steelblue", label="Target position")

# Shade awaiting-step periods
await_blocks = np.where(awaiting_step)[0]
if await_blocks.size > 0:
    ax.scatter(await_blocks, motor_pos[await_blocks],
               color="orange", s=10, label="Awaiting step")

ax.axhline(0, color="gray", lw=1)

ax.set_title("Motor Position and Target")
ax.set_xlabel("Process call index")
ax.set_ylabel("Position (steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()


# ============================================================
# --- FIGURE 4: COMBINED ACTIVITY + DECISION STRIP ---
# ============================================================

fig, ax = plt.subplots(figsize=(16, 8))
shade_trial_states(ax)

for ch in range(C):
    hw_ch = SELECTED_CHANNELS[ch]
    ax.plot(t, ema_fr[:, ch], lw=1.5, color=COL_FR[ch], label=f"EMA FR CH{hw_ch}")
    ax.plot(t, thr_hi[:, ch], "--", color=COL_THR[ch], alpha=0.6)
    ax.plot(t, thr_lo[:, ch], "--", color=COL_THR[ch], alpha=0.4)

ax.set_xlabel("Process call index")
ax.set_ylabel("Firing rate (Hz)")
ax.grid(True)

# --- Decision strip ---
ax2 = ax.twinx()
ax2.set_ylim(-4, 4)
ax2.set_yticks([-3, -2, -1])
ax2.set_yticklabels(["Backward", "Neutral", "Forward"])

ax2.scatter(np.where(decision > 0)[0], np.full(np.sum(decision > 0), -1),
            color="green", marker="^", s=20, label="Forward")

ax2.scatter(np.where(decision < 0)[0], np.full(np.sum(decision < 0), -3),
            color="red", marker="v", s=20, label="Backward")

ax2.scatter(np.where(decision == 0)[0], np.full(np.sum(decision == 0), -2),
            color="black", s=10, label="Neutral")

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, ncol=4, loc="upper center")

ax.set_title("Neural Activity with Trial State and BMI Decisions")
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
