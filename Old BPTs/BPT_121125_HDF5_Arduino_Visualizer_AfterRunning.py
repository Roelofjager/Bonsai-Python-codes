import numpy as np
import matplotlib.pyplot as plt
import h5py
from scipy.signal import butter, filtfilt

# ============================================================
# --- USER SETTINGS ---
# ============================================================
file_path = ""  # <--- IMPORTANT: set your file path here
HP_CUTOFF = 500  # Hz
PLOT_COLORS = ["navy", "red", "green", "orange"]

# ============================================================
# --- FUNCTIONS ---
# ============================================================
def butter_highpass_filter(data, cutoff, fs, order=3):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="high", analog=False)
    return filtfilt(b, a, data)

def load_hdf5_channel(file_path, hardware_ch):
    """
    Load and concatenate all buffers for one hardware channel.
    Also retrieve firing rates, running std, and calibration parameters if present.
    """
    with h5py.File(file_path, "r") as h5f:
        fs = int(h5f["meta"].attrs["sample_rate"])
        samples_per_buffer = int(h5f["meta"].attrs["samples_per_buffer"])
        selected_channels = list(h5f["meta"].attrs["selected_hardware_channels"])
        if hardware_ch not in selected_channels:
            raise ValueError(f"Channel {hardware_ch} not found in stored file.")
        local_idx = selected_channels.index(hardware_ch)

        buffers = sorted(h5f["raw_waveforms"].keys(),
                         key=lambda x: int(x.split("_")[1]))
        traces, all_spikes, firing_rates = [], [], []

        # --- load waveforms + compute FRs ---
        for buf in buffers:
            buf_idx = int(buf.split("_")[1])
            trace = h5f["raw_waveforms"][buf][local_idx]
            traces.append(trace)

            spikes = []
            try:
                spikes = h5f[f"spike_times/{buf}/ch_{hardware_ch}"][:]
            except KeyError:
                pass

            buffer_duration = samples_per_buffer / fs
            fr = len(spikes) / buffer_duration
            firing_rates.append(fr)

            if len(spikes) > 0:
                offset = buf_idx * samples_per_buffer / fs
                all_spikes.extend(spikes + offset)

        # --- optional running std ---
        running_std = None
        try:
            running_std = h5f["metrics/running_std"][:, local_idx]
        except KeyError:
            print(f"[WARN] No running_std data found for channel {hardware_ch}")

        # --- optional calibration data ---
        calib_data = None
        try:
            calib_data = {
                "median": h5f["calibration/median"][:],
                "robust_sd": h5f["calibration/robust_sd"][:],
                "thr_hi": h5f["calibration/thr_hi"][:],
                "thr_lo": h5f["calibration/thr_lo"][:],
                "delta_sd": h5f["calibration"].attrs.get("delta_sd", np.nan)
            }
        except KeyError:
            print(f"[WARN] No calibration data found in file for channel {hardware_ch}")

    trace_data = np.concatenate(traces)
    return trace_data, np.array(all_spikes), np.array(firing_rates), np.array(running_std), calib_data, fs, samples_per_buffer

# ============================================================
# --- MAIN VISUALIZATION ---
# ============================================================
with h5py.File(file_path, "r") as h5f:
    SELECTED_CHANNELS = list(h5f["meta"].attrs["selected_hardware_channels"])
print(f"Detected stored hardware channels: {SELECTED_CHANNELS}")

for hardware_ch in SELECTED_CHANNELS:
    trace, spike_times, firing_rates, running_std, calib_data, fs, spb = load_hdf5_channel(file_path, hardware_ch)
    if np.max(np.abs(trace)) < 1:
        trace *= 1e6  # convert V→µV if necessary

    diff_trace = np.diff(trace, prepend=trace[0])
    hp_trace = butter_highpass_filter(trace, HP_CUTOFF, fs)
    time = np.arange(trace.size) / fs

    print(f"Channel {hardware_ch}: {len(trace)} samples, {len(spike_times)} spikes.")

    # === Plot 1: Raw + Differentiated + Spikes ===
    plt.figure(figsize=(12, 4))
    plt.plot(time, trace, lw=0.7, color=PLOT_COLORS[0], alpha=0.8, label="Raw waveform")
    plt.plot(time, diff_trace, lw=0.6, color=PLOT_COLORS[1], alpha=1, label="Differentiated")
    ymin, ymax = np.min(trace), np.max(trace)
    if spike_times.size:
        spike_y = np.full_like(spike_times, ymin - 0.05 * (ymax - ymin))
        plt.scatter(spike_times, spike_y, color="black", s=80, marker="|", label="Detected spikes")
    plt.title(f"Channel {hardware_ch} — Raw & Differentiated with Spikes")
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (µV)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # === Plot 2: Raw + High-pass filtered ===
    plt.figure(figsize=(12, 4))
    plt.plot(time, trace, lw=0.7, color=PLOT_COLORS[0], alpha=0.8, label="Raw waveform")
    plt.plot(time, hp_trace, lw=0.7, color=PLOT_COLORS[2], alpha=0.9,
             label=f"High-pass {HP_CUTOFF} Hz")
    plt.title(f"Channel {hardware_ch} — Raw & High-pass Filtered")
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (µV)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # === Plot 3: Firing rate + calibration thresholds + running std ===
    num_buffers = firing_rates.size
    buffer_duration = spb / fs
    t_fr = np.arange(num_buffers) * buffer_duration

    plt.figure(figsize=(12, 4))
    plt.plot(t_fr, firing_rates, lw=1.2, color="black", label="Firing rate / buffer")

    # --- Overlay calibration thresholds ---
    if calib_data is not None:
        local_idx = SELECTED_CHANNELS.index(hardware_ch)
        med = calib_data["median"][local_idx]
        thr_hi = calib_data["thr_hi"][local_idx]
        thr_lo = calib_data["thr_lo"][local_idx]
        plt.axhline(med, color="orange", lw=1, linestyle="--", label=f"Median ({med:.2f} Hz)")
        plt.axhline(thr_hi, color="green", lw=1.2, linestyle="-", label=f"High threshold ({thr_hi:.2f} Hz)")
        plt.axhline(thr_lo, color="red", lw=1.2, linestyle="-", label=f"Low threshold ({thr_lo:.2f} Hz)")
    else:
        print(f"[INFO] No calibration thresholds available for channel {hardware_ch}")

    # --- Overlay running std (scaled for visualization) ---
    if running_std is not None and running_std.size > 0:
        rs_scaled = (running_std / np.max(running_std)) * np.max(firing_rates)
        plt.plot(t_fr, rs_scaled, lw=1.0, color="blue", alpha=0.7, label="Running std (scaled)")
    else:
        print(f"[INFO] No running std plotted for channel {hardware_ch}")

    plt.title(f"Channel {hardware_ch} — Firing Rate with Calibration & Running Std")
    plt.xlabel("Time (s)")
    plt.ylabel("Firing rate (Hz)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

# ============================================================
# --- ESCAPE KEY HANDLER TO CLOSE ALL PLOTS ---
# ============================================================
def on_key(event):
    if event.key == 'escape':
        print("Escape pressed — closing all plots.")
        plt.close('all')

for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()
