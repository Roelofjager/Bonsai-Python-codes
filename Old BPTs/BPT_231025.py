import numpy as np
import os
from datetime import datetime

# ==============================================================
# ---- CONFIGURATION PARAMETERS ----
# ==============================================================
SAMPLE_RATE = 20000          # Hz
THRESH_STD = 2.0             # threshold multiplier for spike detection
REFRACTORY_MS = 1.0          # ms
DIFF_ORDER = 1               # 1 = first derivative
NOISE_SMOOTHING = 0.1        # alpha for running std update (0.1 = slow, 0.3 = faster)
BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"

# Set these based on your hardware acquisition config
NUM_CHANNELS = 1
SAMPLES_PER_BUFFER = 1024     # samples per channel in one buffer

# ==============================================================
# ---- INTERNAL STATE (persistent across buffers) ----
# ==============================================================
_fr_history = []         # firing rate history (list of vectors)
_isi_history = []        # ISI history (list of vectors)
_fr_inst_history = []    # instantaneous firing rate history
_timestamp_list = []     # buffer timestamps
_raw_trace_history = []  # raw waveform storage (list of arrays per buffer)
_spike_times_history = [] # spike times per buffer per channel
_running_std = None      # per-channel adaptive noise std (array)

# ==============================================================
# ---- INITIALIZATION ----
# ==============================================================
def start_analysis():
    """Run once at workflow start."""
    global _running_std
    _running_std = np.zeros(NUM_CHANNELS)  # initialize once per session
    print("\n=== Starting data analysis ===")
    print(f"Sampling rate: {SAMPLE_RATE} Hz")
    print(f"Adaptive thresholding: {THRESH_STD} × running std (alpha={NOISE_SMOOTHING})")
    print(f"Expecting {NUM_CHANNELS} channels, {SAMPLES_PER_BUFFER} samples per buffer")

# ==============================================================
# ---- HELPER FUNCTIONS ----
# ==============================================================
def differentiate_signal(trace):
    """Differentiate signal to remove slow oscillations."""
    for _ in range(DIFF_ORDER):
        trace = np.diff(trace, prepend=trace[0])
    return trace

def detect_spikes(trace, ch_idx):
    """
    Detect negative threshold crossings in one channel.
    Uses per-channel adaptive running standard deviation across buffers.
    """
    global _running_std

    std_now = np.std(trace)

    # initialize or update per-channel running noise std
    if _running_std[ch_idx] == 0:
        _running_std[ch_idx] = std_now
    else:
        _running_std[ch_idx] = (
            (1 - NOISE_SMOOTHING) * _running_std[ch_idx] +
            NOISE_SMOOTHING * std_now
        )

    thr = -THRESH_STD * _running_std[ch_idx]
    crossings = np.where((trace[:-1] > thr) & (trace[1:] <= thr))[0]

    # enforce refractory period
    refractory = int(REFRACTORY_MS * SAMPLE_RATE / 1000)
    if len(crossings) == 0:
        return np.array([])
    valid = [crossings[0]]
    for c in crossings[1:]:
        if c - valid[-1] > refractory:
            valid.append(c)
    return np.array(valid)

# ==============================================================
# ---- MAIN PROCESSING FUNCTION ----
# ==============================================================
def process_data(data):
    """
    Process incoming multi-channel buffer(s) from Bonsai.
    Assumes data is a flat 1D array interleaved by channels:
    [ch0_sample0, ch1_sample0, ..., chN_sample0, ch0_sample1, ch1_sample1, ..., chN_sampleM]
    """
    print("\n=== Processing new data chunk ===")
    global _fr_history, _isi_history, _fr_inst_history, _timestamp_list
    global _raw_trace_history, _spike_times_history

    data = np.atleast_1d(data).astype(np.float32)
    total_samples = data.size
    samples_per_full_buffer = NUM_CHANNELS * SAMPLES_PER_BUFFER

    if total_samples % samples_per_full_buffer != 0:
        print(f"Warning: total samples {total_samples} not a multiple of channels * buffer size ({samples_per_full_buffer})")

    num_buffers = total_samples // samples_per_full_buffer
    data = data[:num_buffers * samples_per_full_buffer]
    data = data.reshape(num_buffers, SAMPLES_PER_BUFFER, NUM_CHANNELS)

    fr_vec_all_buffers = []

    for buf_idx in range(num_buffers):
        buffer = data[buf_idx]
        buffer_duration = SAMPLES_PER_BUFFER / SAMPLE_RATE

        fr_vec, isi_vec, fr_inst_vec = [], [], []
        buffer_spike_times = []  
        buffer_raw = []          

        print(f"---- Processing buffer {buf_idx} ----")

        for ch in range(NUM_CHANNELS):
            trace = buffer[:, ch]
            buffer_raw.append(trace)  # store waveform

            trace_diff = differentiate_signal(trace)
            spike_idx = detect_spikes(trace_diff, ch)
            spike_times = spike_idx / SAMPLE_RATE

            buffer_spike_times.append(spike_times)  # store spike times

            print(f"Channel {ch}: Detected {len(spike_idx)} spikes (thr={-THRESH_STD * _running_std[ch]:.3f} µV)")

            # ISI and instantaneous firing rate
            isi = np.diff(spike_times) if len(spike_times) > 1 else []
            fr_inst = 1.0 / isi if len(isi) > 0 else []

            fr = len(spike_idx) / buffer_duration
            fr_vec.append(fr)
            isi_vec.append(np.mean(isi) if len(isi) > 0 else 0.0)
            fr_inst_vec.append(np.mean(fr_inst) if len(fr_inst) > 0 else 0.0)

        _fr_history.append(fr_vec)
        _isi_history.append(isi_vec)
        _fr_inst_history.append(fr_inst_vec)
        _timestamp_list.append(datetime.now().isoformat(timespec="milliseconds"))
        _spike_times_history.append(buffer_spike_times)
        _raw_trace_history.append(buffer_raw)

        fr_vec_all_buffers.append(fr_vec)

    all_fr = np.array(fr_vec_all_buffers)
    mean_fr = np.mean(all_fr) if all_fr.size > 0 else 0.0
    return [mean_fr]

# ==============================================================
# ---- FINALIZATION ----
# ==============================================================
def finalize():
    """
    Called once to save all accumulated results.
    Saves CSVs for:
    - firing_rate_per_buffer.csv
    - ISI_values.csv
    - instantaneous_firing_rate.csv
    - spike_times.csv
    - raw_waveforms.csv
    Each has channels as rows and buffers as columns (where applicable).
    """
    global _fr_history, _isi_history, _fr_inst_history, _timestamp_list
    global _raw_trace_history, _spike_times_history

    if not _fr_history:
        print("No data collected — nothing to save.")
        return

    os.makedirs(BASE_PATH, exist_ok=True)

    fr_array = np.array(_fr_history).T
    isi_array = np.array(_isi_history).T
    fr_inst_array = np.array(_fr_inst_history).T
    n_channels, n_buffers = fr_array.shape

    def _write_matrix(filename, data_array, label):
        csv_path = os.path.join(BASE_PATH, filename)
        with open(csv_path, "w") as f:
            header = ["Channel"] + [f"Buf{i}" for i in range(1, n_buffers + 1)]
            f.write(",".join(header) + "\n")
            for ch in range(n_channels):
                row = [str(ch)] + [f"{x:.4f}" for x in data_array[ch]]
                f.write(",".join(row) + "\n")
        print(f"Saved {label} to {csv_path}")

    _write_matrix("firing_rate_per_buffer.csv", fr_array, "Firing Rate per Buffer")
    _write_matrix("ISI_values.csv", isi_array, "ISI values")
    _write_matrix("instantaneous_firing_rate.csv", fr_inst_array, "Instantaneous FR")

    ts_path = os.path.join(BASE_PATH, "timestamps.csv")
    with open(ts_path, "w") as f:
        f.write("BufferIndex,Timestamp\n")
        for i, ts in enumerate(_timestamp_list):
            f.write(f"{i},{ts}\n")
    print(f"Saved buffer timestamps to {ts_path}")

    # ==============================================================
    # ---- SAVE SPIKE TIMES AND RAW WAVEFORMS ----
    # ==============================================================
    print("Saving spike times and raw waveforms...")

    spike_path = os.path.join(BASE_PATH, "spike_times.csv")
    with open(spike_path, "w") as f:
        f.write("Buffer,Channel,SpikeTimes(s)\n")
        for buf_idx, buf_spikes in enumerate(_spike_times_history):
            for ch_idx, spikes in enumerate(buf_spikes):
                if len(spikes) == 0:
                    f.write(f"{buf_idx},{ch_idx},\n")
                else:
                    times_str = ";".join([f"{t:.6f}" for t in spikes])
                    f.write(f"{buf_idx},{ch_idx},{times_str}\n")
    print(f"Saved spike times to {spike_path}")

    raw_path = os.path.join(BASE_PATH, "raw_waveforms.csv")
    with open(raw_path, "w") as f:
        f.write("Buffer,Channel,RawTrace(V)\n")
        for buf_idx, buf_raw in enumerate(_raw_trace_history):
            for ch_idx, trace in enumerate(buf_raw):
                trace_str = ";".join([f"{v:.6f}" for v in trace])
                f.write(f"{buf_idx},{ch_idx},{trace_str}\n")
    print(f"Saved raw waveforms to {raw_path}")

    print("=== Analysis complete, all results saved. ===")
