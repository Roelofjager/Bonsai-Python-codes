import numpy as np
import matplotlib.pyplot as plt
import h5py
import matplotlib.cm as cm
from datetime import datetime

# ============================================================
# --- USER SETTINGS ---
# ============================================================

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"
FILE_PATH = f"{BASE_PATH}\\{FILE_NAME}"

SAMPLE_RATE = 20000.0  # Hz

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
    meta = h5["meta"]
    viz = h5["viz"]

    trial_state = [s.decode() for s in viz["trial_state"]]
    trial_counter = np.array(viz["trial_counter"])

    ema_fr = np.array(viz["ema_fr"])
    thr_hi = np.array(viz["thr_hi"])
    thr_lo = np.array(viz["thr_lo"])

    motor_pos = np.array(viz["motor_pos"])
    target_pos = np.array(viz["target_pos"])
    decision = np.array(viz["decision"])
    awaiting_step = np.array(viz["awaiting_step"], dtype=bool)

    NUM_CHANNELS = ema_fr.shape[1]
    SELECTED_CHANNELS = list(meta.attrs["selected_channels"])

    # -------------------------
    # RAW NEURAL DATA (optional)
    # -------------------------
    has_raw = "neural" in h5 and "raw_buffers" in h5["neural"]
    if has_raw:
        raw_data = np.array(h5["neural"]["raw_buffers"])
        raw_t = [t.decode() for t in h5["neural"]["raw_timestamps"]]

    # -------------------------
    # TTL DATA (optional)
    # -------------------------
    has_ttl = "ttl" in h5 and "data" in h5["ttl"]
    if has_ttl:
        ttl_data = np.array(h5["ttl"]["data"])
        ttl_t = [t.decode() for t in h5["ttl"]["timestamps"]]

T = len(trial_state)
t = np.arange(T)

# ============================================================
# --- HELPERS ---
# ============================================================

def make_colors(n, cmap_name):
    cmap = cm.get_cmap(cmap_name, n)
    return [cmap(i) for i in range(n)]

COL_FR = make_colors(NUM_CHANNELS, "tab10")
COL_THR = make_colors(NUM_CHANNELS, "Set1")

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
# --- FIGURE 1: FIRING RATES ---
# ============================================================

plt.figure(figsize=(15, 6))
ax = plt.gca()
shade_trial_states(ax)

for ch in range(NUM_CHANNELS):
    hw = SELECTED_CHANNELS[ch]
    ax.plot(t, ema_fr[:, ch], color=COL_FR[ch], lw=1.5, label=f"EMA FR CH{hw}")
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
           color="black", s=15, label="Neutral")

ax.set_yticks([-1, 0, 1])
ax.set_yticklabels(["Backward", "Neutral", "Forward"])
ax.set_title("BMI Decision Trace")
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
# --- FIGURE 4: RAW NEURAL DATA (optional) ---
# ============================================================

if has_raw:
    buf_t = np.array([
        (datetime.fromisoformat(t) - datetime.fromisoformat(raw_t[0])).total_seconds()
        for t in raw_t
    ])

    n_buf, n_samp, n_ch = raw_data.shape
    dt = 1.0 / SAMPLE_RATE

    raw_time = (buf_t[:, None] + np.arange(n_samp)[None, :] * dt).ravel()
    raw_flat = raw_data.reshape(-1, n_ch)

    plt.figure(figsize=(16, 7))
    ax = plt.gca()

    offset = 0.0
    spacing = np.nanstd(raw_flat) * 5.0

    for ch in range(n_ch):
        ax.plot(raw_time, raw_flat[:, ch] + offset, lw=0.4, label=f"Neural ch {ch}")
        offset += spacing

    ax.set_title("Raw Neural Data")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Voltage (offset per channel)")
    ax.grid(True)
    ax.legend(ncol=2)
    plt.tight_layout()

# ============================================================
# --- FIGURE 5: TTL (optional) ---
# ============================================================

if has_ttl:
    buf_t = np.array([
        (datetime.fromisoformat(t) - datetime.fromisoformat(ttl_t[0])).total_seconds()
        for t in ttl_t
    ])

    ttl_time = (buf_t[:, None] + np.arange(ttl_data.shape[1])[None, :] * dt).ravel()
    ttl_flat = ttl_data.reshape(-1)

    plt.figure(figsize=(16, 3))
    ax = plt.gca()

    ax.plot(ttl_time, ttl_flat, color="black", lw=0.6)
    ax.axhline(0.5, color="red", ls="--", lw=1)

    ax.set_ylim(-0.1, 1.1)
    ax.set_title("TTL Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTL level")
    ax.grid(True)
    plt.tight_layout()

# ============================================================
# --- ESC HANDLER ---
# ============================================================

def on_key(event):
    if event.key == "escape":
        plt.close("all")

for fig in plt.get_fignums():
    plt.figure(fig).canvas.mpl_connect("key_press_event", on_key)

plt.show()
