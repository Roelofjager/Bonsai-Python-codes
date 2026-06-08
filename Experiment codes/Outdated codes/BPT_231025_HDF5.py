import numpy as np
import os
import h5py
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
    """
    Detect negative threshold crossings in one channel.
    Uses per-channel adaptive running standard deviation.
    """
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
    Assumes data is a flat 1D array interleaved by *all* acquisition channels.
    Only processes the channels listed in SELECTED_CHANNELS (Open Ephys numbering).
    """
    print("\n=== Processing new data chunk ===")
    global _fr_history, _isi_history, _fr_inst_history, _timestamp_list
    global _raw_trace_history, _spike_times_history

    data = np.atleast_1d(data).astype(np.float32)
    total_samples = data.size

    total_hw_channels = max(SELECTED_CHANNELS)  # total number in recording stream
    samples_per_full_buffer = total_hw_channels * SAMPLES_PER_BUFFER

    if total_samples % samples_per_full_buffer != 0:
        print(f"Warning: total samples {total_samples} not a multiple of channels * buffer size ({samples_per_full_buffer})")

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
            ch_index = hw_ch - 1  # convert Open Ephys channel number to 0-based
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
# ---- FINALIZATION (HDF5 STORAGE) ----
# ==============================================================
def finalize():
    """
    Save results to a single HDF5 file.
    The filename includes the configurable RECORDING_LABEL defined at the top of the script.
    Example:
        RECORDING_LABEL = "Mouse7_reach_task"
        → file saved as 'recording_Mouse7_reach_task.h5'
    """
    global _fr_history, _isi_history, _fr_inst_history, _timestamp_list
    global _raw_trace_history, _spike_times_history

    if not _fr_history:
        print("No data collected — nothing to save.")
        return

    os.makedirs(BASE_PATH, exist_ok=True)

    # === Create file name using the label ===
    file_name = f"recording_{RECORDING_LABEL}.h5"
    file_path = os.path.join(BASE_PATH, file_name)

    print(f"Saving results to {file_path} ...")
    with h5py.File(file_path, "w") as h5f:
        # --- Metadata ---
        meta = h5f.create_group("meta")
        meta.attrs["sample_rate"] = SAMPLE_RATE
        meta.attrs["samples_per_buffer"] = SAMPLES_PER_BUFFER
        meta.attrs["threshold_std"] = THRESH_STD
        meta.attrs["noise_smoothing"] = NOISE_SMOOTHING
        meta.attrs["refractory_ms"] = REFRACTORY_MS
        meta.attrs["selected_hardware_channels"] = SELECTED_CHANNELS
        meta.attrs["num_channels_stored"] = len(SELECTED_CHANNELS)
        meta.attrs["recording_label"] = RECORDING_LABEL  # <— added here

        # --- Raw waveforms ---
        grp_raw = h5f.create_group("raw_waveforms")
        for buf_idx, buf_raw in enumerate(_raw_trace_history):
            data = np.stack(buf_raw)
            grp_raw.create_dataset(f"buffer_{buf_idx}", data=data, compression="gzip")

        # --- Spike times ---
        grp_spikes = h5f.create_group("spike_times")
        for buf_idx, buf_spikes in enumerate(_spike_times_history):
            buf_grp = grp_spikes.create_group(f"buffer_{buf_idx}")
            for local_idx, spikes in enumerate(buf_spikes):
                hw_ch = SELECTED_CHANNELS[local_idx]
                buf_grp.create_dataset(f"ch_{hw_ch}", data=np.array(spikes), compression="gzip")

        # --- Metrics ---
        grp_metrics = h5f.create_group("metrics")
        grp_metrics.create_dataset("firing_rate", data=np.array(_fr_history))
        grp_metrics.create_dataset("isi", data=np.array(_isi_history))
        grp_metrics.create_dataset("inst_firing_rate", data=np.array(_fr_inst_history))

        # --- Timestamps ---
        h5f.create_dataset("timestamps", data=np.string_(_timestamp_list))

    print(f"=== Analysis complete — saved as '{file_name}' ===")
