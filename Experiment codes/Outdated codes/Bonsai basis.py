# ========== This .py file forms the basis of the bridge between Bonsai and Python and defines all functions ==========
import numpy as np

# ==========================================
# ---- Global parameters (edit as needed)
# ==========================================

FS = 20000            # Sampling frequency in Hz (from your Open Ephys board)
THRESHOLD = -4.0      # Spike detection threshold in SD units (negative for extracellular)
REFRACTORY_MS = 1.0   # Minimum distance between spikes (ms)

# ==========================================
# ---- Internal persistent state
# ==========================================

_last_spike_time = None   # remembers last spike time across buffers
_total_samples = 0        # running total of processed samples

# ==========================================
# ---- Core functions
# ==========================================

def differentiate(data):
    """
    Differentiate the signal to remove slow oscillations.
    """
    return np.diff(data, prepend=data[0])


def detect_spikes(data):
    """
    Detect spikes by thresholding the differentiated signal.
    Returns sample indices of detected spikes (within this buffer).
    """
    std = np.std(data)
    thr = THRESHOLD * std
    crossings = np.where(data < thr)[0]

    refractory = int(REFRACTORY_MS * 1e-3 * FS)
    if len(crossings) == 0:
        return np.array([])

    spikes = [crossings[0]]
    for c in crossings[1:]:
        if c - spikes[-1] > refractory:
            spikes.append(c)

    return np.array(spikes)


def get_spike_times(data):
    """
    Detect spikes and convert sample indices to times (seconds).
    """
    spike_indices = detect_spikes(data)
    return spike_indices / FS


def compute_cv2(spike_times):
    """
    Compute the local coefficient of variation (CV2) for spike times.
    """
    if len(spike_times) < 3:
        return np.array([])
    isis = np.diff(spike_times)
    cv2_vals = 2 * np.abs(np.diff(isis)) / (isis[1:] + isis[:-1])
    return cv2_vals


def compute_inst_rate(data):
    """
    Compute instantaneous firing rate (1 / ISI) in Hz.
    Handles buffer boundaries using persistent global variables.
    """
    global _last_spike_time, _total_samples

    # Calculate absolute start time of this buffer
    buffer_start_time = _total_samples / FS
    _total_samples += len(data)

    spike_times = get_spike_times(data)
    if len(spike_times) == 0 and _last_spike_time is None:
        # No spikes yet
        return np.array([])

    abs_spike_times = buffer_start_time + spike_times
    rates = []

    # Handle boundary ISI (between last spike of previous buffer and first spike here)
    if _last_spike_time is not None and len(abs_spike_times) > 0:
        isi = abs_spike_times[0] - _last_spike_time
        if isi > 0:
            rates.append(1.0 / isi)

    # Compute ISIs inside this buffer
    if len(abs_spike_times) > 1:
        isis = np.diff(abs_spike_times)
        rates.extend(1.0 / isis)

    # Update last spike time
    if len(abs_spike_times) > 0:
        _last_spike_time = abs_spike_times[-1]

    return np.array(rates)


def process_signal(data):
    """
    Full pipeline to process one buffer of raw signal:
      - Differentiate signal
      - Detect spikes
      - Compute spike times, CV2, and instantaneous rate
    """
    diff_signal = differentiate(data)
    spike_times = get_spike_times(diff_signal)
    cv2_vals = compute_cv2(spike_times)
    inst_rate = compute_inst_rate(diff_signal)

    return {
        "spike_times": spike_times,
        "cv2": cv2_vals,
        "inst_rate": inst_rate
    }


def reset_state():
    """
    Reset persistent state (useful when starting a new recording).
    """
    global _last_spike_time, _total_samples
    _last_spike_time = None
    _total_samples = 0

# ==========================================
# ---- Example for standalone testing
# ==========================================
if __name__ == "__main__":
    # Example test signal with fake spikes
    t = np.linspace(0, 1, FS)
    signal = np.sin(2 * np.pi * 10 * t) + 0.05 * np.random.randn(len(t))
    signal[::4000] -= 1.5  # inject artificial spikes

    reset_state()
    result = process_signal(signal)

    print(f"Detected {len(result['spike_times'])} spikes")
    print("CV2:", result['cv2'])
    print("Instantaneous rates (Hz):", result['inst_rate'])


