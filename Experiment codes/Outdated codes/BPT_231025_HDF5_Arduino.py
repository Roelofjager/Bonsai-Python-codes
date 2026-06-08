import numpy as np
import os
import h5py
import time
from datetime import datetime
import random

# ==============================================================
# ---- CONFIGURATION PARAMETERS ----
# ==============================================================

SAMPLE_RATE = 20000          # Hz
THRESH_STD = 2.0             # threshold multiplier for spike detection
REFRACTORY_MS = 1.0          # ms
DIFF_ORDER = 1               # 1 = first derivative
NOISE_SMOOTHING = 0.1        # alpha for running std update (0.1 = slow, 0.3 = faster)
BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"

# --- Channel selection (Open Ephys numbering starts at 1) ---
SELECTED_CHANNELS = [3, 33]                                                                     # <-- IMPORTANT: Insert the channels you want to use here 
SAMPLES_PER_BUFFER = 4096
NUM_CHANNELS = len(SELECTED_CHANNELS)

# ==============================================================
# ---- ARDUINO BMI CONTROL PARAMETERS ----
# ==============================================================

USE_ARDUINO = True        # set to False to disable Arduino control
PORT = "COM3"             # Update this to your Arduino's serial port
BAUD = 115200             # Arduino baud rate, use the same as in the Arduino IDE
MIN_INTERVAL_S = 0.05     # cooldown between commands
DELTA_SD = 2.0            # rate threshold band in SDs
CALIB_SECONDS = 5.0       # baseline calibration period (s)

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
_position_history = []

# Arduino state
_last_tx_time = 0.0
_last_cmd = None
_calibrated = False
_baseline_rates = []
_thr_hi = None
_thr_lo = None

# ==============================================================
# ---- MOTOR POSITION TRACKING ----
# ==============================================================

_step_counter = 0                 # current position in step units (0 = home)
STEP_CHUNK = 400                  # same as Arduino's STEP_CHUNK (microsteps per move)
STEP_TO_MM = None                 # conversion factor (mm per step) — set later when measured                   <----- IMPORTANT: set this value after measuring
MAX_STEPS = 100                   # travel safety limit (±100 moves)

# ==============================================================
# ---- OPEN SERIAL PORT ----
# ==============================================================

_arduino = None
if USE_ARDUINO:
        try:
            import serial
            _arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
            time.sleep(2)
            print(f"[SERIAL] Connected to {PORT} at baud rate: {BAUD}")
        except Exception as e:
            print(f"[SERIAL][WARN] Could not open port {PORT}: {e}")
            _arduino = None
else: 
    print("[SERIAL] Arduino control disabled.")

# ==============================================================
# ---- INITIALIZATION ----
# ==============================================================
_buffer_counter = 0

# --------- PRINT SETTINGS ---------
print("\n=== Starting data analysis ===")
print(f"Sampling rate: {SAMPLE_RATE} Hz")
print(f"Selected hardware channels: {SELECTED_CHANNELS}")
print(f"Expecting {NUM_CHANNELS} channels, {SAMPLES_PER_BUFFER} samples per buffer")
print(f"Adaptive thresholding: {THRESH_STD} | running std (alpha={NOISE_SMOOTHING})")
_running_std = np.zeros(NUM_CHANNELS)
if _running_std is not None:
    print("Running std initialized. Both channels set to 0.")
print("=============================================")

def start_analysis():
    """Run once at workflow start."""
    global _running_std
    global _buffer_counter
    _buffer_counter += 1 # Count starts at 1
    print("\n=== New buffer ")
    print(f"[BUFFER {_buffer_counter}] Processing new buffer...")
    print(f"Current running stds: {_running_std.round(3)}")


# ==============================================================
# ---- HELPER FUNCTIONS ----
# ==============================================================

def differentiate_signal(trace):
    """Differentiate signal to remove slow oscillations."""
    return np.diff(trace, prepend=trace[0])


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

# Initialize motor to random start position
def move_to_random_start():
    """Move lick port to a random starting position within range."""
    global _step_counter
    if _arduino is None:
        print("[RANDOM] Arduino not connected, skipping.")
        return

    target = random.randint(-MAX_STEPS//2, MAX_STEPS//2)
    delta = target - _step_counter
    direction = b'F' if delta > 0 else b'B'
    print(f"[RANDOM] Moving from {_step_counter} to {target} ({delta:+d} steps).")

    for _ in range(abs(delta)):
        _arduino.write(direction)
        time.sleep(0.05)

    _step_counter = target
    if STEP_TO_MM is not None:
        pos_mm = _step_counter * STEP_TO_MM
        print(f"[RANDOM] New starting position: {_step_counter} steps ({pos_mm:.2f} mm)")
    else:
        print(f"[RANDOM] New starting position: {_step_counter} steps")

# ==============================================================
# ---- MAIN PROCESSING FUNCTION ----
# ==============================================================

def process_data(data):
    """
    Process incoming multi-channel buffer(s) from Bonsai.
    Performs spike detection, firing-rate estimation, and
    threshold-based BMI control via Arduino.
    """
    print("\n=== Processing new data chunk ===")
    global _fr_history, _isi_history, _fr_inst_history, _timestamp_list
    global _raw_trace_history, _spike_times_history
    global _calibrated, _baseline_rates, _thr_hi, _thr_lo
    global _last_cmd, _last_tx_time

    data = np.atleast_1d(data).astype(np.float32)
    total_samples = data.size
    samples_per_buffer_expected = NUM_CHANNELS * SAMPLES_PER_BUFFER

    if total_samples % samples_per_buffer_expected != 0:
        print(f"Warning: total samples {total_samples} not a multiple of "
            f"selected_channels*buffer size ({samples_per_buffer_expected})")

    num_buffers = total_samples // samples_per_buffer_expected
    data = data[:num_buffers * samples_per_buffer_expected]                 # trim excess
    data = data.reshape(num_buffers, SAMPLES_PER_BUFFER, NUM_CHANNELS)      # reshape

    fr_vec_all_buffers = []

    for buf_idx in range(num_buffers):
        buffer = data[buf_idx]
        buffer_duration = SAMPLES_PER_BUFFER / SAMPLE_RATE
        fr_vec, isi_vec, fr_inst_vec = [], [], []                           # Temporary per-buffer storage
        buffer_spike_times, buffer_raw = [], []                             # For HDF5 storage

        print(f"---- Processing buffer {buf_idx} ----")

        for local_idx, hw_ch in enumerate(SELECTED_CHANNELS):
            ch_index = local_idx                                            # since data is already reshaped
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

    # ============================================================
    # ===========  BMI CONTROL SECTION ===========================
    # ============================================================
    if USE_ARDUINO and (_arduino is not None):
        elapsed_time = len(_fr_history) * (SAMPLES_PER_BUFFER / SAMPLE_RATE)

        # --- collect baseline firing rates for first CALIB_SECONDS ---
        if not _calibrated:
            _baseline_rates.append(mean_fr)
            if elapsed_time >= CALIB_SECONDS:
                med = np.median(_baseline_rates)
                mad = np.median(np.abs(_baseline_rates - med))
                robust_sd = 1.4826 * mad                                    # convert MAD to SD, the factor 1.4826 is for normal distributed data
                _thr_hi = med + DELTA_SD * robust_sd
                _thr_lo = med - DELTA_SD * robust_sd
                _calibrated = True
                print(f"[CALIB] median={med:.2f}, thr_hi={_thr_hi:.2f}, thr_lo={_thr_lo:.2f}")
            return [mean_fr]

        # --- decision logic once calibrated ---
        cmd = None
        if mean_fr >= _thr_hi:
            cmd = "F"
        elif mean_fr <= _thr_lo:
            cmd = "B"

        # --- send only when command changes and cooldown expired ---
        if cmd and cmd != _last_cmd:
            now = time.perf_counter()
            if (now - _last_tx_time) >= MIN_INTERVAL_S:
                try:
                    _arduino.write(cmd.encode("ascii"))
                    _last_tx_time = now
                    # --- Motor position tracking ---
                    global _step_counter
                    if cmd == "F":
                        _step_counter += 1
                    elif cmd == "B":
                        _step_counter -= 1

                    # Log position change
                    _position_history.append(
                        (datetime.now().isoformat(), _step_counter)
                    )

                    # Safety clamp
                    if abs(_step_counter) > MAX_STEPS:
                        print(f"[SAFETY] Travel limit reached ({_step_counter} steps). Stopping motor.")
                        _arduino.write(b'S')
                        _step_counter = max(min(_step_counter, MAX_STEPS), -MAX_STEPS)

                    # Optional position in mm (if STEP_TO_MM defined)
                    if STEP_TO_MM is not None:
                        pos_mm = _step_counter * STEP_TO_MM
                        print(f"[CMD] '{cmd}' sent | rate={mean_fr:.2f} Hz | pos={_step_counter} steps ({pos_mm:.2f} mm)")
                    else:
                        print(f"[CMD] '{cmd}' sent | rate={mean_fr:.2f} Hz | pos={_step_counter} steps")
                except Exception as e:
                    print(f"[SERIAL][WARN] write failed: {e}")
            _last_cmd = cmd

        # --- reset when rate returns to neutral zone ---
        if _last_cmd == "F" and mean_fr < _thr_hi:
            _last_cmd = None
        elif _last_cmd == "B" and mean_fr > _thr_lo:
            _last_cmd = None

    return [mean_fr]

# ==============================================================
# ---- FINALIZATION (HDF5 STORAGE) ----
# ==============================================================

def finalize():
    """
    Save results to HDF5 file and close Arduino connection.
    """
    global _fr_history, _isi_history, _fr_inst_history, _timestamp_list
    global _raw_trace_history, _spike_times_history

    if not _fr_history:
        print("No data collected — nothing to save.")
        return

    os.makedirs(BASE_PATH, exist_ok=True)
    file_path = os.path.join(BASE_PATH, "recording_data.h5")
    print(f"Saving results to {file_path} ...")

    with h5py.File(file_path, "w") as h5f:
        meta = h5f.create_group("meta")
        meta.attrs["sample_rate"] = SAMPLE_RATE
        meta.attrs["samples_per_buffer"] = SAMPLES_PER_BUFFER
        meta.attrs["threshold_std"] = THRESH_STD
        meta.attrs["noise_smoothing"] = NOISE_SMOOTHING
        meta.attrs["refractory_ms"] = REFRACTORY_MS
        meta.attrs["selected_hardware_channels"] = SELECTED_CHANNELS
        meta.attrs["num_channels_stored"] = len(SELECTED_CHANNELS)

        grp_raw = h5f.create_group("raw_waveforms")
        for buf_idx, buf_raw in enumerate(_raw_trace_history):
            data = np.stack(buf_raw)
            grp_raw.create_dataset(f"buffer_{buf_idx}", data=data, compression="gzip")

        grp_spikes = h5f.create_group("spike_times")
        for buf_idx, buf_spikes in enumerate(_spike_times_history):
            buf_grp = grp_spikes.create_group(f"buffer_{buf_idx}")
            for local_idx, spikes in enumerate(buf_spikes):
                hw_ch = SELECTED_CHANNELS[local_idx]
                buf_grp.create_dataset(f"ch_{hw_ch}", data=np.array(spikes), compression="gzip")

        grp_metrics = h5f.create_group("metrics")
        grp_metrics.create_dataset("firing_rate", data=np.array(_fr_history))
        grp_metrics.create_dataset("isi", data=np.array(_isi_history))
        grp_metrics.create_dataset("inst_firing_rate", data=np.array(_fr_inst_history))
        h5f.create_dataset("timestamps", data=np.string_(_timestamp_list))

    if USE_ARDUINO and (_arduino is not None):
        try:
            _arduino.write(b'S')
            _arduino.close()
            print("[SERIAL] Port closed.")
        except Exception:
            pass

    print(f"=== Analysis complete, file saved successfully ({len(SELECTED_CHANNELS)} channel(s)). ===")
