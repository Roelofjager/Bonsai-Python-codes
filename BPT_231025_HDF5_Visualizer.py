import numpy as np
import matplotlib.pyplot as plt
import h5py
from scipy.signal import butter, filtfilt

# ============================================================
# --- USER SETTINGS ---
# ============================================================
base_path = r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai\Spike detection BPT\Results"
file_path = f"{base_path}/recording_data_converted.h5"
HP_CUTOFF = 500  # Hz
PLOT_COLORS = ["navy", "red", "green"]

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
    Uses channel metadata to find the correct stored index and spikes.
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
        traces, all_spikes = [], []

        for buf in buffers:
            buf_idx = int(buf.split("_")[1])
            trace = h5f["raw_waveforms"][buf][local_idx]
            traces.append(trace)

            # spikes are saved under "ch_<hardware number>"
            try:
                spikes = h5f[f"spike_times/{buf}/ch_{hardware_ch}"][:]
                if spikes.size:
                    offset = buf_idx * samples_per_buffer / fs
                    all_spikes.extend(spikes + offset)
            except KeyError:
                pass

    # concatenate all waveform buffers into one long continuous trace
    trace_data = np.concatenate(traces)
    return trace_data, np.array(all_spikes), fs

# ============================================================
# --- MAIN VISUALIZATION ---
# ============================================================
with h5py.File(file_path, "r") as h5f:
    SELECTED_CHANNELS = list(h5f["meta"].attrs["selected_hardware_channels"])
print(f"Detected stored hardware channels: {SELECTED_CHANNELS}")

for hardware_ch in SELECTED_CHANNELS:
    # --- Load and reconstruct full trace ---
    trace, spike_times, fs = load_hdf5_channel(file_path, hardware_ch)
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
        plt.scatter(spike_times, spike_y, color="black", s=80, marker="|", label="Spikes")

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

plt.show()
