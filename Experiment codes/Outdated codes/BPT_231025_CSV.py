import numpy as np
import os
from datetime import datetime
import csv

# ==============================================================
# ---- CONFIGURATION PARAMETERS ----
# ==============================================================
SAMPLE_RATE = 20000          # Hz
THRESH_STD = 2.0             # threshold multiplier for spike detection
REFRACTORY_MS = 1.0          # ms
DIFF_ORDER = 1               # 1 = first derivative
NOISE_SMOOTHING = 0.1        # alpha for running std update (0.1 = slow, 0.3 = faster)
BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"

# --- Editable label for this recording ---
RECORDING_LABEL = "Mouse7_reach_task"   # <== change this before each measurement

# --- Channel selection (Open Ephys hardware numbering starts at 1) ---
SELECTED_CHANNELS = [3, 33]   # e.g., record from hardware channels 3 and 33
SAMPLES_PER_BUFFER = 1024     # samples per channel per buffer
NUM_CHANNELS = len(SELECTED_CHANNELS)

# ==============================================================
# ---- INTERNAL STATE ----
# ==============================================================
_fr_history = []
_isi_history = []
_fr_inst_history = []
_timestamp_list = []
_raw_trace_history = []
_spike_times_history = []
_running_std = None  # array per channel

# ==============================================================
# ---- INITIALIZATION ----
# ==============================================================
def start_analysis():
    """Run once at workflow start."""
    global _running_std
    _running_std = np.zeros(NUM_CHANNELS)
    print("\n=== Starting data analysis ===")
    print(f"Sampling rate: {SAMPLE_RATE} Hz")
    print(f"Recording label: {RECORDING_LABEL}")
    print(f"Selected hardware channels: {SELECTED_CHANNELS}")
    print(f"Expecting {NUM_CHANNELS} channels, {SAMPLES_PER_BUFFER} samples per buffer")
    print(f"Adaptive thresholding: {THRESH_STD} × running std (alpha={NOISE_SMOOTHING})")

# ==============================================================
# ---- HELPER FUNCTIONS ----
# ==============================================================
def differentiate_signal(trace):
    """Differentiate signal to remove slow oscillations."""
    for _ in range(DIFF_ORDER):
        trace = np.diff(trace, prepend=trace[0])
    return trace

def detect_spikes(trace, ch_idx):
    """Detect negative threshold crossings in one channel."""
    global _running_std

    std_now = np.std(trace)
    if _running_std[ch_idx] == 0:
        _running_std[ch_idx] = std_now
    else:
        _running_std[ch_idx] = (
            (1 - NOISE_SMOOTHING) * _running_std[ch_idx]
            + NOISE_SMOOTHING * std_now
        )

    thr = -THRESH_STD * _running_std[ch_idx]
    crossings = np.where((trace[:-1] > thr) & (trace[1:] <= thr))[0]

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
    """Process incoming multi-channel buffer(s) from Bonsai."""
    print("\n=== Processing new data chunk ===")
    global _fr_history, _isi_history, _fr_inst_history, _timestamp_list
    global _raw_trace_history, _spike_times_history

    data = np.atleast_1d(data).astype(np.float32)
    total_samples = data.size
    total_hw_channels = max(SELECTED_CHANNELS)
    samples_per_full_buffer = total_hw_channels * SAMPLES_PER_BUFFER

    if total_samples % samples_per_full_buffer != 0:
        print(f"Warning: total samples {total_samples} not a multiple of {samples_per_full_buffer}")

    num_buffers = total_samples // samples_per_full_buffer
    data = data[:num_buffers * samples_per_full_buffer]
    data = data.reshape(num_buffers, SAMPLES_PER_BUFFER, total_hw_channels)

    fr_vec_all_buffers = []

    for buf_idx in range(num_buffers):
        buffer = data[buf_idx]
        buffer_duration = SAMPLES_PER_BUFFER / SAMPLE_RATE

        fr_vec, isi_vec, fr_inst_vec = [], [], []
        buffer_spike_times, buffer_raw = [], []

        print(f"---- Processing buffer {buf_idx} ----")

        for local_idx, hw_ch in enumerate(SELECTED_CHANNELS):
            ch_index = hw_ch - 1
            trace = buffer[:, ch_index]
            buffer_raw.append(trace)

            trace_diff = differentiate_signal(trace)
            spike_idx = detect_spikes(trace_diff, local_idx)
            spike_times = spike_idx / SAMPLE_RATE
            buffer_spike_times.append(spike_times)

            print(f"Hardware channel {hw_ch}: Detected {len(spike_idx)} spikes "
                  f"(thr={-THRESH_STD * _running_std[local_idx]:.3f})")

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
# ---- FINALIZATION (CSV STORAGE) ----
# ==============================================================
def finalize():
    """
    Save all results as CSV files with recording label.
    Creates one folder per recording:
        /Results/Roelof/recording_<RECORDING_LABEL>/
    """
    global _fr_history, _isi_history, _fr_inst_history, _timestamp_list
    global _raw_trace_history, _spike_times_history

    if not _fr_history:
        print("No data collected — nothing to save.")
        return

    # === Create labeled folder ===
    folder_path = os.path.join(BASE_PATH, f"recording_{RECORDING_LABEL}")
    os.makedirs(folder_path, exist_ok=True)
    print(f"Saving CSV files to {folder_path} ...")

    n_channels = len(SELECTED_CHANNELS)
    n_buffers = len(_raw_trace_history)

    # --- Helper function ---
    def _write_matrix(filename, data_array, label):
        csv_path = os.path.join(folder_path, filename)
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["HardwareChannel"] + [f"Buf{i}" for i in range(1, n_buffers + 1)]
            writer.writerow(header)
            for local_idx, hw_ch in enumerate(SELECTED_CHANNELS):
                row = [hw_ch] + [f"{x:.4f}" for x in np.array(data_array)[:, local_idx]]
                writer.writerow(row)
        print(f"Saved {label} → {csv_path}")

    # --- Write metrics ---
    _write_matrix("firing_rate_per_buffer.csv", _fr_history, "Firing rates")
    _write_matrix("ISI_values.csv", _isi_history, "ISI values")
    _write_matrix("instantaneous_firing_rate.csv", _fr_inst_history, "Instantaneous FR")

    # --- Write timestamps ---
    ts_path = os.path.join(folder_path, "timestamps.csv")
    with open(ts_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["BufferIndex", "Timestamp"])
        for i, ts in enumerate(_timestamp_list):
            writer.writerow([i, ts])
    print(f"Saved timestamps → {ts_path}")

    # --- Write spike times ---
    spike_path = os.path.join(folder_path, "spike_times.csv")
    with open(spike_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Buffer", "HardwareChannel", "SpikeTimes(s)"])
        for buf_idx, buf_spikes in enumerate(_spike_times_history):
            for local_idx, spikes in enumerate(buf_spikes):
                hw_ch = SELECTED_CHANNELS[local_idx]
                if len(spikes) == 0:
                    writer.writerow([buf_idx, hw_ch, ""])
                else:
                    writer.writerow([buf_idx, hw_ch, ";".join([f"{t:.6f}" for t in spikes])])
    print(f"Saved spike times → {spike_path}")

    # --- Write raw waveforms ---
    raw_path = os.path.join(folder_path, "raw_waveforms.csv")
    with open(raw_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Buffer", "HardwareChannel", "RawTrace(V)"])
        for buf_idx, buf_raw in enumerate(_raw_trace_history):
            for local_idx, trace in enumerate(buf_raw):
                hw_ch = SELECTED_CHANNELS[local_idx]
                trace_str = ";".join([f"{v:.6f}" for v in trace])
                writer.writerow([buf_idx, hw_ch, trace_str])
    print(f"Saved raw waveforms → {raw_path}")

    print(f"=== Analysis complete — results stored in '{folder_path}' ===")
