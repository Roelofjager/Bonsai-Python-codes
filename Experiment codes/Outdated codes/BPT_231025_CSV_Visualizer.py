import numpy as np
import matplotlib.pyplot as plt
import os
import csv
from scipy.signal import butter, filtfilt

# ============================================================
# --- USER SETTINGS ---
# ============================================================
base_path = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
recording_label = "Mouse7_reach_task"      # change to match your recording
folder_path = os.path.join(base_path, f"recording_{recording_label}")

SAMPLE_RATE = 20000        # Hz
SAMPLES_PER_BUFFER = 1024  # must match recording
HP_CUTOFF = 500            # Hz
PLOT_COLORS = ["navy", "red", "green"]

# ============================================================
# --- FUNCTIONS ---
# ============================================================
def butter_highpass_filter(data, cutoff, fs, order=3):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="high", analog=False)
    return filtfilt(b, a, data)

def load_waveform_csv(folder_path):
    """Load all buffers and concatenate them for each hardware channel."""
    waveform_file = os.path.join(folder_path, "raw_waveforms.csv")
    if not os.path.exists(waveform_file):
        raise FileNotFoundError("raw_waveforms.csv not found in the selected folder.")

    data_by_channel = {}
    with open(waveform_file, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            buf_idx = int(row[0])
            hw_ch = int(row[1])
            values = np.array([float(v) for v in row[2].split(";") if v.strip()], dtype=float)
            data_by_channel.setdefault(hw_ch, {})[buf_idx] = values

    # Concatenate buffers in order for each channel
    traces = {}
    for hw_ch, buffers in data_by_channel.items():
        ordered = [buffers[i] for i in sorted(buffers.keys())]
        traces[hw_ch] = np.concatenate(ordered)
    return traces

def load_spiketimes_csv(folder_path):
    """Load spike times and convert local (per-buffer) times to global times."""
    spike_file = os.path.join(folder_path, "spike_times.csv")
    if not os.path.exists(spike_file):
        raise FileNotFoundError("spike_times.csv not found in the selected folder.")

    spikes_by_channel = {}
    with open(spike_file, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            buf_idx = int(row[0])
            hw_ch = int(row[1])
            if not row[2].strip():
                continue
            local_times = np.array([float(v) for v in row[2].split(";") if v.strip()], dtype=float)
            offset = buf_idx * SAMPLES_PER_BUFFER / SAMPLE_RATE
            global_times = local_times + offset
            spikes_by_channel.setdefault(hw_ch, []).extend(global_times)
    # Convert to arrays
    for hw_ch in spikes_by_channel:
        spikes_by_channel[hw_ch] = np.array(sorted(spikes_by_channel[hw_ch]))
    return spikes_by_channel

# ============================================================
# --- MAIN VISUALIZATION ---
# ============================================================
print(f"Loading recording from: {folder_path}")
traces = load_waveform_csv(folder_path)
spikes = load_spiketimes_csv(folder_path)
channels = sorted(traces.keys())

print(f"Found channels: {channels}")
for hw_ch in channels:
    trace = traces[hw_ch]
    spike_times = spikes.get(hw_ch, np.array([]))

    if np.max(np.abs(trace)) < 1:
        trace *= 1e6  # convert V→µV if necessary

    diff_trace = np.diff(trace, prepend=trace[0])
    hp_trace = butter_highpass_filter(trace, HP_CUTOFF, SAMPLE_RATE)
    time = np.arange(trace.size) / SAMPLE_RATE

    print(f"Channel {hw_ch}: {len(trace)} samples, {len(spike_times)} spikes")

    # --- Plot 1: Raw + Differentiated + Spikes ---
    plt.figure(figsize=(12, 4))
    plt.plot(time, trace, lw=0.7, color=PLOT_COLORS[0], alpha=0.8, label="Raw waveform")
    plt.plot(time, diff_trace, lw=0.6, color=PLOT_COLORS[1], alpha=1, label="Differentiated")
    ymin, ymax = np.min(trace), np.max(trace)
    if spike_times.size:
        spike_y = np.full_like(spike_times, ymin - 0.05 * (ymax - ymin))
        plt.scatter(spike_times, spike_y, color="black", s=80, marker="|", label="Spikes")

    plt.title(f"{recording_label} — Channel {hw_ch}: Raw & Differentiated with Spikes")
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (µV)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # --- Plot 2: Raw + High-pass filtered ---
    plt.figure(figsize=(12, 4))
    plt.plot(time, trace, lw=0.7, color=PLOT_COLORS[0], alpha=0.8, label="Raw waveform")
    plt.plot(time, hp_trace, lw=0.7, color=PLOT_COLORS[2], alpha=0.9,
             label=f"High-pass {HP_CUTOFF} Hz")
    plt.title(f"{recording_label} — Channel {hw_ch}: Raw & High-pass Filtered")
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (µV)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

plt.show()
