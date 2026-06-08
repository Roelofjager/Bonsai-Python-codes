# =====================================================================================================================================================================================================|
# ---- BPT_041125_HDF5_Arduino.py ----                                                                                                                                                                 |
# =====================================================================================================================================================================================================|
import numpy as np
import os
import h5py
import time
from datetime import datetime
import random

# ==============================================================
# ---- CONFIGURATION PARAMETERS ----
# ==============================================================

RECORDING_SPECIFICATION =    "041125_Arduino_BMI_test"
RECORDING_TITLE =            f"recording_data_{RECORDING_SPECIFICATION}.h5"
SAMPLE_RATE = 20000          # Hz
THRESH_STD = 2.0             # threshold multiplier for spike detection
REFRACTORY_MS = 1.0          # ms
DIFF_ORDER = 1               # 1 = first derivative, 2 = second derivative etc.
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
MIN_INTERVAL_S = 0.05     # cooldown between commands, buffer at 4096 data points lasts 0.2 seconds so 50 ms is safe and it allows for 1 command per buffer
DELTA_SD = 2.0            # rate threshold band in SDs
CALIB_SECONDS = 5.0       # baseline calibration period (s)
USE_ENCODER_MODE = False   # or True                                                            <------- Set to True if the Arduino should be running the RotaryEncoder sketch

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
_running_std_history = []

# Arduino state
_last_tx_time = 0.0
_last_cmd = None
_calibrated = False
_baseline_rates_ch = [[] for _ in range(NUM_CHANNELS)]
_thr_hi = np.zeros(NUM_CHANNELS)
_thr_lo = np.zeros(NUM_CHANNELS)

# ==============================================================
# ---- MOTOR POSITION TRACKING ----
# ==============================================================

_step_counter = 0                 # current position in step units (0 = home)
STEP_CHUNK = 400                  # same as Arduino's STEP_CHUNK (microsteps per move), with the step_to_mm below this is 5 mm per move
STEP_TO_MM = 0.0125               # mm per microstep, based on 40 mm per revolution and 3200 microsteps/rev
MAX_STEPS = 100                   # travel safety limit (±100 moves)

# ==============================================================
# ---- TRIAL CONTROL PARAMETERS ----
# ==============================================================

# --- Timing parameters (seconds) ---
MAX_TRIAL_DURATION = 10.0       # time the mouse has to reach target
HOLD_TIME_REQUIRED = 1.0        # must stay near target for reward
REST_TIME = 5.0                 # rest between trials (adjustable)

# --- Spatial parameters (steps) ---
POSITION_TOLERANCE = 3          # how close to home counts as "success" measured in steps

# --- Internal trial state ---
_trial_state = "REST"           # REST | ACTIVE | OUTCOME
_trial_start_time = None
_trial_counter = 0
_trial_success = False
_hold_start_time = None
_last_trial_end = None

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

            if USE_ENCODER_MODE:
                _arduino.write(b"RotaryEncoder\n")
                print("[SERIAL] Arduino in RotaryEncoder mode.")
            else:
                _arduino.write(b"NeuralBMI\n")
                print("[SERIAL] Arduino in NeuralBMI mode.")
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
print(f"The HDF5 file will be saved to: {os.path.join(BASE_PATH, RECORDING_TITLE)}")

_running_std = np.zeros(NUM_CHANNELS)
if _running_std is not None:
    print("Running std initialized. Both channels set to 0.")
print("=============================================")

def start_analysis():
    """Run once at workflow start. Is called every time a new buffer arrives"""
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
    """Move lick port to a random starting position (left or right, away from home)."""
    global _step_counter
    if _arduino is None:
        print("[RANDOM] Arduino not connected, skipping.")
        return

    LEFT_RANGE  = (-int(0.75 * MAX_STEPS), -int(0.25 * MAX_STEPS))
    RIGHT_RANGE = ( int(0.25 * MAX_STEPS),  int(0.75 * MAX_STEPS))

    # Choose side randomly
    if random.random() < 0.5:
        target = random.randint(*LEFT_RANGE)
    else:
        target = random.randint(*RIGHT_RANGE)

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
# ---- TRIAL STATE MACHINE FUNCTIONS ----
# ==============================================================

def update_trial_logic(mean_fr):
    """
    Called once per buffer to update trial state.
    Handles rest, active control, and trial outcomes.
    """
    global _trial_state, _trial_start_time, _trial_counter
    global _trial_success, _hold_start_time, _last_trial_end

    now = time.perf_counter()

    # 1. REST PHASE ----------------------------------------------------------
    if _trial_state == "REST":
        if _last_trial_end is None or (now - _last_trial_end) >= REST_TIME:
            # Start a new trial
            move_to_random_start()
            _trial_start_time = now
            _trial_state = "ACTIVE"
            _trial_counter += 1
            print(f"[TRIAL {_trial_counter}] Started.")

    # 2. ACTIVE CONTROL PHASE -----------------------------------------------
    elif _trial_state == "ACTIVE":
        # Check for success
        if abs(_step_counter) <= POSITION_TOLERANCE:
            if not _trial_success:
                _trial_success = True
                _hold_start_time = now
            elif (now - _hold_start_time) >= HOLD_TIME_REQUIRED:
                print(f"[TRIAL {_trial_counter}] SUCCESS")
                end_trial(success=True)
        else:
            _trial_success = False  # reset if moved away again

        # Check for timeout (fail)
        if (now - _trial_start_time) >= MAX_TRIAL_DURATION:
            print(f"[TRIAL {_trial_counter}] FAIL (timeout)")
            end_trial(success=False)

def end_trial(success):
    """Handle trial outcome and transition to rest."""
    global _trial_state, _last_trial_end, _trial_success
    if success:
        print("[TRIAL] Reward delivered automatically by lick port.")
    else:
        print("[TRIAL] No reward this trial.")

    _trial_state = "REST"
    _trial_success = False
    _last_trial_end = time.perf_counter()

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
    global _raw_trace_history, _spike_times_history, _running_std_history
    global _calibrated, _baseline_rates_ch, _thr_hi, _thr_lo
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
        _running_std_history.append(_running_std.copy())


    all_fr = np.array(fr_vec_all_buffers)
    mean_fr = np.mean(all_fr) if all_fr.size > 0 else 0.0

    # ============================================================
    # ===========  BMI CONTROL SECTION ===========================
    # ============================================================
    if USE_ARDUINO and (_arduino is not None):
        elapsed_time = len(_fr_history) * (SAMPLES_PER_BUFFER / SAMPLE_RATE)

        # --------------------------------------------------------
        # --- 1. CALIBRATION PHASE -------------------------------
        # --------------------------------------------------------
        if not _calibrated:
            # Collect per-channel firing rates across all buffers in this call
            for buf_idx in range(all_fr.shape[0]):
                for ch_idx in range(NUM_CHANNELS):
                    _baseline_rates_ch[ch_idx].append(all_fr[buf_idx, ch_idx])

            # Check if enough time has passed to finish calibration
            if elapsed_time >= CALIB_SECONDS:
                for ch_idx in range(NUM_CHANNELS):
                    rates = np.array(_baseline_rates_ch[ch_idx])

                    # Skip empty or invalid channels safely
                    if rates.size < 3:
                        print(f"[CALIB][WARN] Not enough data for channel {SELECTED_CHANNELS[ch_idx]} — using defaults.")
                        _thr_hi[ch_idx] = np.mean(rates) if rates.size > 0 else 0.0
                        _thr_lo[ch_idx] = _thr_hi[ch_idx]
                        continue

                    # Robust stats: median & MAD-based SD
                    med = np.median(rates)
                    mad = np.median(np.abs(rates - med))
                    robust_sd = 1.4826 * mad
                    _thr_hi[ch_idx] = med + DELTA_SD * robust_sd
                    _thr_lo[ch_idx] = med - DELTA_SD * robust_sd

                    print(f"[CALIB][CH{SELECTED_CHANNELS[ch_idx]}] median={med:.2f}, hi={_thr_hi[ch_idx]:.2f}, lo={_thr_lo[ch_idx]:.2f}")

                _calibrated = True
                print(f"[CALIB] Completed after {elapsed_time:.1f}s using {len(_baseline_rates_ch[0])} buffers.")

            # During calibration, return overall mean rate (for Bonsai monitoring)
            return [float(np.mean(all_fr))]

        # --------------------------------------------------------
        # --- 2. ACTIVE CONTROL PHASE ----------------------------
        # --------------------------------------------------------
        fr_deviation = []

        # Compute channel-wise deviation relative to its thresholds
        for ch_idx in range(NUM_CHANNELS):
            fr_now = float(np.mean(all_fr[:, ch_idx]))  # works for 1 or many buffers

            if fr_now >= _thr_hi[ch_idx]:
                fr_deviation.append(1)
            elif fr_now <= _thr_lo[ch_idx]:
                fr_deviation.append(-1)
            else:
                fr_deviation.append(0)

        # Combine channel "votes" into one decision
        decision = np.mean(fr_deviation)

        cmd = None
        if decision > 0:
            cmd = "F"
        elif decision < 0:
            cmd = "B"

        # --------------------------------------------------------
        # --- 3. SEND COMMAND IF NEEDED --------------------------
        # --------------------------------------------------------
        if cmd:
            now = time.perf_counter()
            if (now - _last_tx_time) >= MIN_INTERVAL_S:
                try:
                    _arduino.write(cmd.encode("ascii"))
                    _last_tx_time = now

                    # Update virtual position
                    global _step_counter
                    _step_counter += 1 if cmd == "F" else -1
                    _position_history.append( (datetime.now().isoformat(timespec="milliseconds"), _step_counter) )  # log position with timestamp

                    # Safety limits
                    if abs(_step_counter) > MAX_STEPS:
                        print(f"[SAFETY] Travel limit reached ({_step_counter} steps). Stopping motor.")
                        _arduino.write(b'S')
                        _step_counter = max(min(_step_counter, MAX_STEPS), -MAX_STEPS)

                    pos_str = f"{_step_counter} steps"
                    print(f"[CMD] '{cmd}' sent | rates={np.round(all_fr.mean(0),2)} Hz | pos={pos_str}")

                except Exception as e:
                    print(f"[SERIAL][WARN] write failed: {e}")
                _last_cmd = cmd # Moved inside the time check

        # --- Reset logic: only reset when ALL channels return to neutral zone ---
        neutral = True
        for ch_idx in range(NUM_CHANNELS):
            fr_now = float(np.mean(all_fr[:, ch_idx]))
            if fr_now >= _thr_hi[ch_idx] or fr_now <= _thr_lo[ch_idx]:
                neutral = False
                break

        if neutral:
            _last_cmd = None

        # --------------------------------------------------------
        # --- 4. UPDATE TRIAL LOGIC ------------------------------
        # --------------------------------------------------------
        update_trial_logic(float(np.mean(all_fr)))

        return [float(np.mean(all_fr))]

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
    file_path = os.path.join(BASE_PATH, RECORDING_TITLE)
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
        grp_metrics.create_dataset("running_std", data=np.array(_running_std_history))
        h5f.create_dataset("timestamps", data=np.string_(_timestamp_list))

        # --- Calibration parameters logging ---
        if _calibrated:
            grp_calib = h5f.create_group("calibration")
            grp_calib.create_dataset("median", data=np.array([np.median(r) for r in _baseline_rates_ch]))
            grp_calib.create_dataset("robust_sd", data=np.array([
                1.4826 * np.median(np.abs(np.array(r) - np.median(r))) for r in _baseline_rates_ch
            ]))
            grp_calib.create_dataset("thr_hi", data=_thr_hi)
            grp_calib.create_dataset("thr_lo", data=_thr_lo)
            grp_calib.attrs["delta_sd"] = DELTA_SD
            grp_calib.attrs["calibration_time_s"] = CALIB_SECONDS
            print("[HDF5] Saved calibration parameters.")

        # --- Motor position history logging---
        if _position_history:
            grp_motor = h5f.create_group("motor_position")
            times, steps = zip(*_position_history)
            grp_motor.create_dataset("timestamps", data=np.string_(times))
            grp_motor.create_dataset("steps", data=np.array(steps))
            if STEP_TO_MM is not None:
                grp_motor.create_dataset("position_mm", data=np.array(np.array(steps) * STEP_TO_MM))
            print(f"[HDF5] Saved motor position history ({len(steps)} entries).")

    if USE_ARDUINO and (_arduino is not None):
        try:
            _arduino.write(b'S')
            _arduino.close()
            print("[SERIAL] Port closed.")
        except Exception:
            pass

    print(f"=== Analysis complete, file saved successfully ({len(SELECTED_CHANNELS)} channel(s)). ===")
