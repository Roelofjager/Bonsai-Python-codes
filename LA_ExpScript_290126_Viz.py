import numpy as np
import matplotlib.pyplot as plt
import h5py
import matplotlib.cm as cm
from datetime import datetime

# ============================================================
# --- USER SETTINGS ---
# ============================================================

BASE_PATH = r"\\freenasc\WhiskerStore\Users\Roelof\Tests December 8\Results"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

SAMPLE_RATE = 20000.0  # Hz (must match Bonsai)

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

    ema_fr = np.array(viz["ema_fr"])
    thr_hi = np.array(viz["thr_hi"])
    thr_lo = np.array(viz["thr_lo"])

    motor_pos = np.array(viz["motor_pos"])
    target_pos = np.array(viz["target_pos"])
    decision = np.array(viz["decision"])
    awaiting_step = np.array(viz["awaiting_step"], dtype=bool)

    trial_state = [s.decode() for s in viz["trial_state"]]
    trial_counter = np.array(viz["trial_counter"])

    # -------------------------
    # RAW NEURAL DATA
    # -------------------------
    has_raw = "bonsai" in h5 and "raw_data" in h5["bonsai"]
    if has_raw:
        raw_data = np.array(h5["bonsai"]["raw_data"])
        raw_t_raw = [t.decode() for t in h5["bonsai"]["raw_timestamps"]]

    # -------------------------
    # TTL DATA
    # -------------------------
    has_ttl = "bonsai" in h5 and "ttl_data" in h5["bonsai"]
    if has_ttl:
        ttl_data = np.array(h5["bonsai"]["ttl_data"])
        ttl_t_raw = [t.decode() for t in h5["bonsai"]["ttl_timestamps"]]

T, C = ema_fr.shape
t = np.arange(T)

# ============================================================
# --- COLOR HELPERS ---
# ============================================================

def make_colors(n, cmap_name):
    cmap = cm.get_cmap(cmap_name, n)
    return [cmap(i) for i in range(n)]

COL_FR = make_colors(C, "tab10")
COL_THR = make_colors(C, "Set1")

# ============================================================
# --- HELPER: SHADE TRIAL STATES ---
# ============================================================

def shade_trial_states(ax):
    start = 0
    for i in range(1, T):
        if trial_state[i] != trial_state[i - 1]:
            ax.axvspan(
                start, i,
                color=STATE_COLORS.get(trial_state[i - 1], "white"),
                alpha=0.3
            )
            start = i
    ax.axvspan(
        start, T,
        color=STATE_COLORS.get(trial_state[-1], "white"),
        alpha=0.3
    )

# ============================================================
# --- FIGURE 1: FIRING RATES + THRESHOLDS ---
# ============================================================

plt.figure(figsize=(15, 7))
ax = plt.gca()
shade_trial_states(ax)

for ch in range(C):
    hw_ch = SELECTED_CHANNELS[ch]
    ax.plot(t, ema_fr[:, ch], lw=1.5, color=COL_FR[ch], label=f"EMA FR CH{hw_ch}")
    ax.plot(t, thr_hi[:, ch], "--", color=COL_THR[ch], alpha=0.7)
    ax.plot(t, thr_lo[:, ch], "--", color=COL_THR[ch], alpha=0.4)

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

await_idx = np.where(awaiting_step)[0]
if await_idx.size:
    ax.scatter(await_idx, motor_pos[await_idx], s=10, color="orange", label="Awaiting step")

ax.axhline(0, color="gray", lw=1)
ax.set_title("Motor Position and Target")
ax.set_xlabel("Process call index")
ax.set_ylabel("Position (steps)")
ax.grid(True)
ax.legend()
plt.tight_layout()

# ============================================================
# --- FIGURE 4: RAW NEURAL DATA ---
# ============================================================

if has_raw:
    raw_buf_t = np.array([
        (datetime.fromisoformat(t) - datetime.fromisoformat(raw_t_raw[0])).total_seconds()
        for t in raw_t_raw
    ])

    n_buf, n_samp, n_ch = raw_data.shape
    dt = 1.0 / SAMPLE_RATE

    raw_t = (raw_buf_t[:, None] + np.arange(n_samp)[None, :] * dt).ravel()
    raw_flat = raw_data.reshape(-1, n_ch)

    plt.figure(figsize=(16, 7))
    ax = plt.gca()

    offset = 0.0
    spacing = np.nanstd(raw_flat) * 5.0

    for ch in range(n_ch):
        ax.plot(raw_t, raw_flat[:, ch] + offset, lw=0.4, label=f"Neural ch {ch}")
        offset += spacing

    ax.set_title("Raw Neural Data (Bonsai)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Voltage (offset per channel)")
    ax.grid(True)
    ax.legend(ncol=2)
    plt.tight_layout()

# ============================================================
# --- FIGURE 5: TTL (LICK PORT) ---
# ============================================================

if has_ttl:
    ttl_buf_t = np.array([
        (datetime.fromisoformat(t) - datetime.fromisoformat(ttl_t_raw[0])).total_seconds()
        for t in ttl_t_raw
    ])

    ttl_t = (ttl_buf_t[:, None] + np.arange(ttl_data.shape[1])[None, :] * dt).ravel()
    ttl_flat = ttl_data.reshape(-1)

    plt.figure(figsize=(16, 3))
    ax = plt.gca()

    ax.plot(ttl_t, ttl_flat, color="black", lw=0.6)
    ax.axhline(0.5, color="red", ls="--", lw=1, label="TTL threshold")

    ax.set_ylim(-0.1, 1.1)
    ax.set_title("TTL Signal (Reward / Lick Port)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTL level")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

# ============================================================
# --- ESCAPE KEY HANDLER ---
# ============================================================

def on_key(event):
    if event.key == "escape":
        print("ESC pressed, closing all plots.")
        plt.close("all")

for fig_num in plt.get_fignums():
    plt.figure(fig_num).canvas.mpl_connect("key_press_event", on_key)

plt.show()
