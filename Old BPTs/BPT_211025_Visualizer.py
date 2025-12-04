import numpy as np
import matplotlib.pyplot as plt
import csv
from scipy.signal import butter, filtfilt

# === Configuration ===
base_path = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
SAMPLE_RATE = 20000        # Hz
SAMPLES_PER_BUFFER = 1024  # samples per buffer per channel
NUM_CHANNELS = 1           # number of channels recorded
HP_CUTOFF = 500            # Hz for high-pass filtering

# === Functions ===
def load_waveform_csv(path):
    """Load all buffers and concatenate them into one continuous trace."""
    all_traces = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            try:
                values = [float(v) for v in row[2].split(";") if v.strip()]
                all_traces.extend(values)
            except (IndexError, ValueError):
                pass
    return np.array(all_traces, dtype=float)

def load_spiketimes_csv(path):
    """Load spike times and convert local (per-buffer) times to global times (seconds)."""
    all_spikes = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader)  # skip header line: Buffer,Channel,SpikeTimes(s)
        for row in reader:
            try:
                buf_idx = int(row[0])
                local_times = [float(v) for v in row[2].split(";") if v.strip()]
                if not local_times:
                    continue
                buffer_offset = buf_idx * SAMPLES_PER_BUFFER / SAMPLE_RATE
                global_times = [t + buffer_offset for t in local_times]
                all_spikes.extend(global_times)
            except (IndexError, ValueError):
                pass
    return np.array(all_spikes, dtype=float)

def butter_highpass_filter(data, cutoff, fs, order=3):
    """Apply a Butterworth high-pass filter."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    return filtfilt(b, a, data)

# === Load data ===
trace_data = load_waveform_csv(f"{base_path}/raw_waveforms.csv")
spike_times = load_spiketimes_csv(f"{base_path}/spike_times.csv")

# === Check scale and convert to µV if necessary ===
print(f"Waveform mean: {np.mean(trace_data):.3f}, std: {np.std(trace_data):.3f}")
if np.max(np.abs(trace_data)) < 1:
    trace_data *= 1e6  # convert from V to µV

# === Compute derived signals ===
diff_data = np.diff(trace_data, prepend=trace_data[0])
hp_data = butter_highpass_filter(trace_data, HP_CUTOFF, SAMPLE_RATE)

# === Generate time axis ===
time = np.arange(trace_data.size) / SAMPLE_RATE

# === Plot 1: Raw + Differentiated waveform ===
plt.figure(figsize=(12, 4))
plt.plot(time, trace_data, linewidth=0.7, color="navy", alpha=0.8, label="Waveform")
plt.plot(time, diff_data, linewidth=0.6, color="red", alpha=1, label="Differentiated Waveform")

ymin, ymax = np.min(trace_data), np.max(trace_data)
spike_y = np.full_like(spike_times, ymin - 0.05 * (ymax - ymin))
plt.scatter(spike_times, spike_y, color="black", s=100, marker="|", label="Detected spikes")

plt.title("Raw & Differentiated Waveform with Detected Spikes")
plt.xlabel("Time (s)")
plt.ylabel("Voltage (µV)")
plt.legend()
plt.grid(True)
plt.tight_layout()

# === Plot 2: High-pass filtered waveform ===
plt.figure(figsize=(12, 4))
plt.plot(time, trace_data, linewidth=0.7, color="navy", alpha=0.8, label="Waveform")
plt.plot(time, hp_data, color='green', linewidth=0.7, label=f"High-pass ({HP_CUTOFF} Hz)")
plt.title("High-pass Filtered Waveform")
plt.xlabel("Time (s)")
plt.ylabel("Voltage (µV)")
plt.legend()
plt.grid(True)
plt.tight_layout()

# === Plot 3: Fourier Transform (spectrum) ===
n = len(trace_data)
freqs = np.fft.rfftfreq(n, d=1/SAMPLE_RATE)
fft_raw = np.abs(np.fft.rfft(trace_data))
fft_hp = np.abs(np.fft.rfft(hp_data))

plt.figure(figsize=(10, 4))
plt.plot(freqs, fft_raw, color="navy", alpha=0.7, label="Raw waveform")
plt.plot(freqs, fft_hp, color="green", alpha=0.8, label=f"High-passed ({HP_CUTOFF} Hz)")
plt.title("Fourier Transform Comparison: Raw vs. High-pass")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (a.u.)")
plt.xlim(0, SAMPLE_RATE / 2)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()
