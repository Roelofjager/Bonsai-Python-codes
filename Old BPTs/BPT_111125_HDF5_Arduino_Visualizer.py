import numpy as np
import matplotlib.pyplot as plt
import h5py
from scipy.signal import butter, filtfilt

# ============================================================
# --- USER SETTINGS ---
# ============================================================                                                  # CHANGE THESE SETTINGS AS NEEDED
RECORDING_SPECIFICATION =       "041125_Arduino_BMI_test"                                                       # <--- IMPORTANT: set your recording specification here
RECORIDNG_TITLE =               f"recording_data_{RECORDING_SPECIFICATION}.h5"                                  # <--- IMPORTANT: set your recording title here
base_path =                     r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai\Spike detection BPT\Results"      # <--- IMPORTANT: set your base path here
file_path =                     f"{base_path}/recording_data_converted.h5"                                      # <--- IMPORTANT: set your file path here
HP_CUTOFF =                     500  # Hz
DELTA_SD =                      1.5   # try 1.5–3.0 to test thresholds
PLOT_COLORS =                   ["navy", "red", "green", "orange"]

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
    Also reconstruct per-buffer firing rates if not stored.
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
        firing_rates = []

        for buf in buffers:
            buf_idx = int(buf.split("_")[1])
            trace = h5f["raw_waveforms"][buf][local_idx]
            traces.append(trace)

            # spikes are saved under "ch_<hardware number>"
            spikes = []
            try:
                spikes = h5f[f"spike_times/{buf}/ch_{hardware_ch}"][:]
            except KeyError:
                pass

            # Compute per-buffer firing rate (Hz)
            buffer_duration = samples_per_buffer / fs
            fr = len(spikes) / buffer_duration
            firing_rates.append(fr)

            # accumulate spikes with correct time offset for plotting
            if len(spikes) > 0:
                offset = buf_idx * samples_per_buffer / fs
                all_spikes.extend(spikes + offset)

    trace_data = np.concatenate(traces)
    return trace_data, np.array(all_spikes), np.array(firing_rates), fs, samples_per_buffer

# ============================================================
# --- MAIN VISUALIZATION ---
# ============================================================
with h5py.File(file_path, "r") as h5f:
    SELECTED_CHANNELS = list(h5f["meta"].attrs["selected_hardware_channels"])
print(f"Detected stored hardware channels: {SELECTED_CHANNELS}")

for hardware_ch in SELECTED_CHANNELS:
    # --- Load full trace and firing rates ---
    trace, spike_times, firing_rates, fs, spb = load_hdf5_channel(file_path, hardware_ch)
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

    # === Plot 3: Firing rate per buffer with ±DELTA_SD band ===
    num_buffers = firing_rates.size
    buffer_duration = spb / fs
    t_fr = np.arange(num_buffers) * buffer_duration

    med = np.median(firing_rates)
    mad = np.median(np.abs(firing_rates - med))
    robust_sd = 1.4826 * mad
    thr_hi = med + DELTA_SD * robust_sd
    thr_lo = med - DELTA_SD * robust_sd

    plt.figure(figsize=(12, 4))
    plt.plot(t_fr, firing_rates, lw=1.2, color="black", label="Firing rate / buffer")
    plt.fill_between(t_fr, thr_lo, thr_hi, color="lightgray", alpha=0.4,
                     label=f"±{DELTA_SD:.1f} SD band")
    plt.axhline(med, color="orange", lw=1, linestyle="--", label="Median baseline")
    plt.title(f"Channel {hardware_ch} — Firing rate per buffer (ΔSD={DELTA_SD}) \n Data is sampled at 20 kHz and buffers are {spb} samples long")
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

# Attach event handler to all current figures
for fig_num in plt.get_fignums():
    fig = plt.figure(fig_num)
    fig.canvas.mpl_connect('key_press_event', on_key)


plt.show()
