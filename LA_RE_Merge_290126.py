# ============================================================
# Merged Bonsai + Python + Arduino linear stage controller
# Supports: RE, BMI, dry training, live acquisition, optional TTL reward logging
#
# Notes on Bonsai input (defensive):
# - Bonsai may call process_data(x) with:
#   1) neural buffer only (numpy array-like)
#   2) TTL buffer only
#   3) a tuple/list: (neural, ttl)
#   4) a dict-like with keys {"neural","ttl"} or {"raw","ttl"}
#   5) None (dry training or dummy Exec output)
# This script will not crash if any data is missing.
#
# Critical hardware contract:
# - Arduino is the single source of truth for motor position.
# - Python never increments motor_pos directly.
# - Python updates motor_pos only from serial messages:
#     "POS:<int>" or "STEP:<dir> POS:<int> SRC:<ENC|BMI>"
# ============================================================

import os
import time
import random
from datetime import datetime

import numpy as np
import h5py

# ============================================================
# REQUIRED CONFIGURATION BLOCK
# ============================================================

# Experiment selection
CONTROL_MODE = "RE"  # "RE" or "BMI"

# Saving toggles
SAVE_NEURAL_DATA = True
SAVE_TTL_DATA = True
EXPECT_REWARD = False
USE_REWARD_FOR_SUCCESS = False
USE_POSITION_FOR_SUCCESS = True

# Acquisition defaults
SAMPLE_RATE = 20000
SAMPLES_PER_BUFFER = 4096

# Channel configuration (for live acquisition neural buffers)
SELECTED_CHANNELS = [3, 33]  # hardware IDs, any length
NUM_CHANNELS = len(SELECTED_CHANNELS)

# Travel and trial parameters
MAX_TRAVEL = 30  # must match Arduino
POSITION_TOLERANCE = 2
REST_TIME = 10.0
HOLD_TIME_REQUIRED = 1.0
MAX_TRIAL_DURATION = 45.0
MIN_STEP_INTERVAL_S = 0.02

# File path and filename settings
BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "MERGED"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

# Arduino serial settings
PORT = "COM3"
BAUD = 115200

# TTL reward detection
TTL_HIGH_THRESHOLD = 2.5  # adjust to your lick-port sampling amplitude

# ============================================================
# BMI DECODER SETTINGS (preserved behavior from live acquisition script)
# ============================================================

# Calibration and recalibration
CALIB_STEPS = 30
RECAL_WINDOW = 50
RECAL_INTERVAL = 20
DELTA_SD = 1.5

# Optional neural simulation (used when no neural buffer is present)
BASELINE_MEAN = 80
BASELINE_NOISE = 8
EMA_ALPHA = 0.25
EVENT_PROB = 0.10
BURST_MAG = (15, 45)
DIP_MAG = (15, 45)

# Live spike extraction
THRESH_STD = 2.0
REFRACTORY_MS = 1.0
NOISE_SMOOTHING = 0.1

# ============================================================
# INTERNAL STATE
# ============================================================

# Serial and motor state
arduino = None
serial_alive = False

motor_pos = 0
last_motor_pos = None
awaiting_step = False
last_cmd_time = 0.0

# Arduino mode cache (informational)
last_reported_mode = None  # "ENCODER" / "BMI" / "LOCK" as reported by Arduino

# Trial state machine
trial_state = "REST"  # REST, POSITIONING, ACTIVE (and BMI internal CALIBRATING)
trial_counter = 0
trial_start_time = None
hold_start_time = None
last_trial_end = None

# Targets (logical units)
start_target = 0
active_target = 0  # success target in ACTIVE
target_pos = 0     # motor command target in BMI (positioning and BMI active)

# Reward tracking
reward_detected = False
reward_events = []  # list of (timestamp_iso, detected_bool, extra_str)
_last_ttl_high = False

# BMI decoder internal variables
step_count = 0
last_recal_step = 0

ema_fr = np.zeros(NUM_CHANNELS, dtype=float)
baseline_store = [[] for _ in range(NUM_CHANNELS)]
rolling_buffer = [[] for _ in range(NUM_CHANNELS)]
thr_hi = np.zeros(NUM_CHANNELS, dtype=float)
thr_lo = np.zeros(NUM_CHANNELS, dtype=float)
_running_std = np.zeros(NUM_CHANNELS, dtype=float)

fr_history = []
thr_hi_history = []
thr_lo_history = []
time_history = []

# Logs (always)
position_log = []   # (ts_iso, pos)
step_log = []       # (ts_iso, dir, pos, src)
mode_log = []       # (ts_iso, mode_str)
limit_log = []      # (ts_iso, dir_symbol)
move_done_log = []  # (ts_iso,)

trial_snapshots = []  # (ts_iso, trial_counter, trial_state, motor_pos, start_target, active_target, reward_detected)

# Optional raw Bonsai logs
bonsai_raw_log = []
bonsai_raw_time_log = []
bonsai_ttl_log = []
bonsai_ttl_time_log = []

# Print header control
_header_printed = False

# BMI calibration gate: we keep CALIBRATING as in original BMI live script
_bmi_calibrating = True if CONTROL_MODE == "BMI" else False
if CONTROL_MODE != "BMI":
    # For RE we do not require decoder calibration, but we keep arrays valid.
    _bmi_calibrating = False

# ============================================================
# UTILS
# ============================================================

def _now_iso_ms() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _clamp_travel(x: int) -> int:
    return int(np.clip(int(x), -MAX_TRAVEL, MAX_TRAVEL))


def _choose_random_target() -> int:
    left = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    right = (int(0.25 * MAX_TRAVEL), int(0.75 * MAX_TRAVEL))
    return int(random.randint(*(left if random.random() < 0.5 else right)))


# ============================================================
# SERIAL HELPERS
# ============================================================

def safe_write(payload: bytes) -> bool:
    global serial_alive
    if not serial_alive or arduino is None:
        return False
    try:
        arduino.write(payload)
        return True
    except Exception:
        serial_alive = False
        return False


def set_mode_encoder():
    # Arduino handles RE ACTIVE beeps when entering/leaving encoder mode.
    safe_write(b"R\n")


def set_mode_bmi():
    safe_write(b"N\n")


def set_mode_lock():
    safe_write(b"T\n")


def signal_active_enter_if_needed():
    # Only in BMI CONTROL_MODE we must explicitly beep for ACTIVE enter.
    if CONTROL_MODE == "BMI":
        safe_write(b"A")


def signal_active_exit_if_needed():
    # Only in BMI CONTROL_MODE we must explicitly beep for ACTIVE exit.
    if CONTROL_MODE == "BMI":
        safe_write(b"a")


def read_arduino_messages():
    """
    Non-blocking serial parser.
    Clears awaiting_step on POS change or STEP receipt.
    Never updates motor_pos except from POS/STEP lines.
    """
    global motor_pos, last_motor_pos, awaiting_step, serial_alive, last_reported_mode

    if not serial_alive or arduino is None:
        return

    try:
        while arduino.in_waiting > 0:
            line = arduino.readline().decode(errors="ignore").strip()
            if not line:
                continue

            ts = _now_iso_ms()

            if line.startswith("READY"):
                # informational
                continue

            if line.startswith("MODE:"):
                m = line.split(":", 1)[1].strip()
                last_reported_mode = m
                mode_log.append((ts, m))
                continue

            if line.startswith("POS:"):
                try:
                    pos_val = int(line.split(":", 1)[1])
                except Exception:
                    continue
                last_motor_pos = motor_pos
                motor_pos = pos_val
                position_log.append((ts, motor_pos))
                if last_motor_pos is None or motor_pos != last_motor_pos:
                    awaiting_step = False
                continue

            if line.startswith("STEP:"):
                # Example: "STEP:-1 POS:3 SRC:ENC"
                parts = line.split()
                try:
                    direction = int(parts[0].split(":", 1)[1])
                except Exception:
                    continue

                pos_val = None
                src = None
                for p in parts:
                    if p.startswith("POS:"):
                        try:
                            pos_val = int(p.split(":", 1)[1])
                        except Exception:
                            pos_val = None
                    elif p.startswith("SRC:"):
                        src = p.split(":", 1)[1]

                if pos_val is not None:
                    last_motor_pos = motor_pos
                    motor_pos = pos_val
                    position_log.append((ts, motor_pos))

                step_log.append((ts, direction, pos_val if pos_val is not None else motor_pos, src if src is not None else ""))

                awaiting_step = False
                continue

            if line.startswith("LIMIT:"):
                symbol = line.split(":", 1)[1].strip()
                limit_log.append((ts, symbol))
                # No movement occurs on LIMIT.
                awaiting_step = False
                continue

            if line.startswith("MOVE_DONE"):
                move_done_log.append((ts,))
                # MOVE_DONE indicates completion, but we still wait for POS update if any.
                # awaiting_step is cleared on POS/STEP; do not clear here to preserve ordering.
                continue

            # Unknown lines are ignored to preserve robustness.
    except Exception:
        serial_alive = False


# ============================================================
# BONSAI INPUT INGEST
# ============================================================

def _as_1d_float(x):
    if x is None:
        return None
    try:
        arr = np.asarray(x)
    except Exception:
        return None
    if arr.size == 0:
        return None
    return arr.astype(np.float32).ravel()


def _ingest_bonsai_input(data):
    """
    Returns: (neural_buf, ttl_buf)
    Each is either ndarray-like or None.
    """
    if data is None:
        return None, None

    # dict-like
    if isinstance(data, dict):
        neural = data.get("neural", data.get("raw", data.get("data", None)))
        ttl = data.get("ttl", data.get("TTL", None))
        return neural, ttl

    # tuple/list
    if isinstance(data, (tuple, list)) and len(data) >= 2:
        return data[0], data[1]

    # Heuristic: if 1D length equals SAMPLES_PER_BUFFER, treat as TTL if EXPECT_REWARD or SAVE_TTL_DATA
    arr1d = _as_1d_float(data)
    if arr1d is not None and arr1d.ndim == 1 and arr1d.size == SAMPLES_PER_BUFFER and (EXPECT_REWARD or SAVE_TTL_DATA):
        return None, data

    # Otherwise treat as neural
    return data, None


# ============================================================
# TTL HANDLING
# ============================================================

def _process_ttl(ttl_buf):
    """
    TTL is optional. If EXPECT_REWARD is False, ignore TTL entirely.
    Detection:
      reward_detected = True if any sample > TTL_HIGH_THRESHOLD OR rising edge detected.
    Logs reward events with timestamps.
    """
    global reward_detected, _last_ttl_high

    if not EXPECT_REWARD:
        return

    x = _as_1d_float(ttl_buf)
    if x is None:
        return

    # Ensure length expectation, but do not crash.
    if x.size < SAMPLES_PER_BUFFER:
        # Accept short buffers in dry runs, still compute.
        pass

    high_any = bool(np.any(x > float(TTL_HIGH_THRESHOLD)))

    # Rising edge detection based on thresholded high
    high_now = high_any
    rising = (not _last_ttl_high) and high_now
    _last_ttl_high = high_now

    detected = high_any or rising
    if detected:
        reward_detected = True
        reward_events.append((_now_iso_ms(), True, "ttl_detected"))


# ============================================================
# BMI NEURAL PROCESSING (live acquisition compatible, but optional)
# ============================================================

def simulate_fr():
    fr = []
    for _ in range(NUM_CHANNELS):
        base = BASELINE_MEAN + np.random.randn() * BASELINE_NOISE
        r = random.random()
        if r < EVENT_PROB:
            base += np.random.uniform(*BURST_MAG)
        elif r < 2 * EVENT_PROB:
            base -= np.random.uniform(*DIP_MAG)
        fr.append(max(0.0, float(base)))
    return np.array(fr, dtype=float)


def differentiate_signal(trace: np.ndarray) -> np.ndarray:
    trace = np.asarray(trace, dtype=np.float32)
    return np.diff(trace, prepend=trace[0])


def detect_spikes(trace_diff: np.ndarray, ch_idx: int) -> np.ndarray:
    global _running_std

    std_now = float(np.std(trace_diff))
    if _running_std[ch_idx] == 0.0:
        _running_std[ch_idx] = std_now
    else:
        _running_std[ch_idx] = (1.0 - NOISE_SMOOTHING) * _running_std[ch_idx] + NOISE_SMOOTHING * std_now

    thr = -THRESH_STD * _running_std[ch_idx]

    crossings = np.where((trace_diff[:-1] > thr) & (trace_diff[1:] <= thr))[0]
    if crossings.size == 0:
        return np.array([], dtype=int)

    refractory = int(REFRACTORY_MS * SAMPLE_RATE / 1000.0)
    valid = [int(crossings[0])]
    for c in crossings[1:]:
        if int(c) - valid[-1] > refractory:
            valid.append(int(c))
    return np.array(valid, dtype=int)


def compute_fr_from_data(neural_buf) -> np.ndarray:
    """
    Compute firing rate (Hz) per channel from one Bonsai buffer.
    If buffer is missing or too small, returns zeros.
    Expected layout: interleaved samples of NUM_CHANNELS over SAMPLES_PER_BUFFER.
    """
    if neural_buf is None:
        return np.zeros(NUM_CHANNELS, dtype=float)

    x = _as_1d_float(neural_buf)
    if x is None:
        return np.zeros(NUM_CHANNELS, dtype=float)

    expected = int(NUM_CHANNELS * SAMPLES_PER_BUFFER)
    if x.size < expected:
        # Defensive: do not crash, return zeros.
        return np.zeros(NUM_CHANNELS, dtype=float)

    if x.size > expected:
        x = x[:expected]

    buf = x.reshape(SAMPLES_PER_BUFFER, NUM_CHANNELS)
    buffer_duration = SAMPLES_PER_BUFFER / float(SAMPLE_RATE)

    fr_raw = np.zeros(NUM_CHANNELS, dtype=float)
    for ch in range(NUM_CHANNELS):
        trace = buf[:, ch]
        trace_diff = differentiate_signal(trace)
        spike_idx = detect_spikes(trace_diff, ch)
        fr_raw[ch] = float(spike_idx.size) / buffer_duration

    return fr_raw


def _update_bmi_decoder(neural_buf):
    """
    Updates ema_fr, thresholds, and returns decision_val in [-1, 0, +1] average voting.
    Preserves original calibration + rolling recalibration behavior.
    If neural data is absent, uses simulate_fr().
    """
    global step_count, last_recal_step, ema_fr, thr_hi, thr_lo, _bmi_calibrating

    step_count += 1

    # Compute FR
    if neural_buf is None:
        fr_raw = simulate_fr()
    else:
        fr_raw = compute_fr_from_data(neural_buf)

    if step_count == 1:
        ema_fr[:] = fr_raw
    else:
        ema_fr[:] = EMA_ALPHA * fr_raw + (1.0 - EMA_ALPHA) * ema_fr

    fr_history.append(ema_fr.copy())
    time_history.append(_now_iso_ms())

    # Calibration phase (BMI only)
    if _bmi_calibrating:
        for ch in range(NUM_CHANNELS):
            baseline_store[ch].append(float(ema_fr[ch]))

        if step_count >= int(CALIB_STEPS):
            for ch in range(NUM_CHANNELS):
                arr = np.array(baseline_store[ch], dtype=float)
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med)))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd

            last_recal_step = step_count
            _bmi_calibrating = False

        thr_hi_history.append(thr_hi.copy())
        thr_lo_history.append(thr_lo.copy())

        return 0.0, True  # decision, still_calibrating

    # Rolling recalibration
    for ch in range(NUM_CHANNELS):
        rolling_buffer[ch].append(float(ema_fr[ch]))
        if len(rolling_buffer[ch]) > int(RECAL_WINDOW):
            rolling_buffer[ch].pop(0)

    if (step_count - last_recal_step) >= int(RECAL_INTERVAL):
        last_recal_step = step_count
        for ch in range(NUM_CHANNELS):
            buf = np.array(rolling_buffer[ch], dtype=float)
            if buf.size > 2:
                med = float(np.median(buf))
                mad = float(np.median(np.abs(buf - med)))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd

    thr_hi_history.append(thr_hi.copy())
    thr_lo_history.append(thr_lo.copy())

    # Decision voting
    votes = []
    for ch in range(NUM_CHANNELS):
        if ema_fr[ch] >= thr_hi[ch]:
            votes.append(1)
        elif ema_fr[ch] <= thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    decision_val = float(np.mean(votes))
    return decision_val, False


# ============================================================
# MOTOR COMMAND (BMI only) - Arduino enforces limits
# ============================================================

def step_one_toward_target(current_target: int) -> str:
    """
    Sends one BMI step toward current_target using 'F'/'B'.
    Respects MIN_STEP_INTERVAL_S and awaiting_step.
    Does not update motor_pos locally.
    """
    global awaiting_step, last_cmd_time

    tgt = _clamp_travel(current_target)
    delta = int(tgt - motor_pos)

    if delta == 0:
        return "-"

    if awaiting_step:
        return "."

    now = time.perf_counter()
    if (now - last_cmd_time) < float(MIN_STEP_INTERVAL_S):
        return "."

    cmd = b"F" if delta > 0 else b"B"
    if safe_write(cmd):
        awaiting_step = True
        last_cmd_time = now
        return cmd.decode("ascii")
    return "X"


# ============================================================
# TRIAL STATE MACHINE (shared)
# ============================================================

def _enter_rest():
    global trial_state, last_trial_end, hold_start_time, trial_start_time, reward_detected
    trial_state = "REST"
    set_mode_lock()
    last_trial_end = time.perf_counter()
    hold_start_time = None
    trial_start_time = None
    reward_detected = False


def _begin_positioning():
    global trial_state, start_target, target_pos
    trial_state = "POSITIONING"
    start_target = _choose_random_target()
    target_pos = start_target
    set_mode_bmi()  # positioning always uses BMI stepping


def _begin_active():
    global trial_state, trial_start_time, hold_start_time

    trial_state = "ACTIVE"
    trial_start_time = time.perf_counter()
    hold_start_time = None

    if CONTROL_MODE == "RE":
        # Encoder controls stage; Arduino handles enter beep.
        set_mode_encoder()
    else:
        # BMI controls stage; we must explicitly beep for ACTIVE enter.
        set_mode_bmi()
        signal_active_enter_if_needed()


def _end_trial(success: bool):
    # On ACTIVE exit, BMI must send 'a'. RE must not.
    signal_active_exit_if_needed()
    _enter_rest()


def _success_logic_tick():
    """
    Implements:
      position_ok = abs(motor_pos - active_target) <= POSITION_TOLERANCE
      reward_ok = reward_detected if EXPECT_REWARD else True
      success gating:
        if USE_POSITION_FOR_SUCCESS: success &= position_ok
        if USE_REWARD_FOR_SUCCESS: success &= reward_ok
      If success continuously true for HOLD_TIME_REQUIRED => success.
      Enforce MAX_TRIAL_DURATION.
    """
    global hold_start_time

    now = time.perf_counter()

    position_ok = abs(int(motor_pos) - int(active_target)) <= int(POSITION_TOLERANCE)
    reward_ok = bool(reward_detected) if EXPECT_REWARD else True

    success = True
    if USE_POSITION_FOR_SUCCESS:
        success = success and position_ok
    if USE_REWARD_FOR_SUCCESS:
        success = success and reward_ok

    if success:
        if hold_start_time is None:
            hold_start_time = now
        elif (now - hold_start_time) >= float(HOLD_TIME_REQUIRED):
            return True, "SUCCESS"
    else:
        hold_start_time = None

    if trial_start_time is not None and (now - trial_start_time) >= float(MAX_TRIAL_DURATION):
        return True, "TIMEOUT"

    return False, ""


def tick(neural_buf, ttl_buf):
    """
    Advances trial state machine by one tick.
    Returns a tuple: (cmd_sent, decision_val, extra_status)
    """
    global trial_counter, active_target, target_pos

    # Always parse Arduino first
    read_arduino_messages()

    # TTL update (optional)
    _process_ttl(ttl_buf)

    cmd_sent = "-"
    decision_val = None
    extra = ""

    now = time.perf_counter()

    # REST
    if trial_state == "REST":
        set_mode_lock()
        if last_trial_end is None or (now - last_trial_end) >= float(REST_TIME):
            trial_counter += 1
            _begin_positioning()
            extra = "new_trial"
        return cmd_sent, decision_val, extra

    # POSITIONING (always BMI stepping toward start_target)
    if trial_state == "POSITIONING":
        set_mode_bmi()
        cmd_sent = step_one_toward_target(start_target)
        if int(motor_pos) == int(start_target):
            # When positioning complete, set ACTIVE target (success target).
            # For both RE and BMI, we define active_target as 0 by default unless user wants otherwise.
            # This preserves original BMI live script success check around 0 while keeping RE active_target explicit.
            # You can change active_target here if needed for your task design.
            active_target = 0
            _begin_active()
            extra = "enter_active"
        return cmd_sent, decision_val, extra

    # ACTIVE
    if trial_state == "ACTIVE":
        # Control-mode specific behavior
        if CONTROL_MODE == "RE":
            # No Python-driven movement; mouse drives encoder in Arduino.
            set_mode_encoder()
        else:
            # BMI: update target_pos based on decoder decision, then step toward target_pos.
            set_mode_bmi()

            decision_val, still_calib = _update_bmi_decoder(neural_buf)
            if still_calib:
                extra = "calibrating"
            else:
                if decision_val > 0:
                    target_pos += 1
                elif decision_val < 0:
                    target_pos -= 1
                target_pos = _clamp_travel(target_pos)

            cmd_sent = step_one_toward_target(target_pos)

        done, reason = _success_logic_tick()
        if done:
            _end_trial(success=(reason == "SUCCESS"))
            extra = reason

        return cmd_sent, decision_val, extra

    # Fallback
    return cmd_sent, decision_val, extra


# ============================================================
# STATUS PRINTING (one clean line per tick)
# ============================================================

def _print_status_line(cmd_sent, decision_val, extra):
    """
    One clean line per tick, no em dashes.
    """
    global _header_printed

    if not _header_printed:
        print("STATE       TRIAL | POS  | START | ACTIVE | TGT   | DLT  | REW | AWAIT | CMD | DEC    | EXTRA")
        print("------------------------------------------------------------------------------------------------")
        _header_printed = True

    if trial_state == "POSITIONING":
        tgt = int(start_target)
    elif trial_state == "ACTIVE":
        tgt = int(target_pos) if CONTROL_MODE == "BMI" else int(active_target)
    else:
        tgt = int(start_target)  # informational

    dlt = int(tgt - int(motor_pos))
    rew = 1 if (reward_detected and EXPECT_REWARD) else 0

    if decision_val is None:
        dec_str = "NA"
    else:
        dec_str = f"{decision_val:+.2f}"

    extra_str = extra if extra else ""

    print(
        f"[{trial_state:<10}] "
        f"{trial_counter:5d} | "
        f"{int(motor_pos):4d} | "
        f"{int(start_target):5d} | "
        f"{int(active_target):6d} | "
        f"{int(tgt):5d} | "
        f"{int(dlt):+4d} | "
        f"{rew:3d} | "
        f"{int(awaiting_step):5d} | "
        f"{cmd_sent:>3s} | "
        f"{dec_str:>6s} | "
        f"{extra_str}"
    )


# ============================================================
# SERIAL SETUP
# ============================================================

def _init_serial():
    global arduino, serial_alive
    try:
        import serial  # local import for Bonsai environments
        arduino = serial.Serial(PORT, BAUD, timeout=0.1)
        time.sleep(2.0)
        serial_alive = True
        set_mode_lock()
        print(f"[SERIAL] Connected on {PORT} at {BAUD}. Mode LOCK.")
    except Exception as e:
        arduino = None
        serial_alive = False
        print("[SERIAL] Arduino not connected:", e)


_init_serial()

# Startup banner (kept concise; status lines print every tick)
print(f"[CONFIG] CONTROL_MODE={CONTROL_MODE} SAVE_NEURAL_DATA={SAVE_NEURAL_DATA} SAVE_TTL_DATA={SAVE_TTL_DATA} EXPECT_REWARD={EXPECT_REWARD}")
print(f"[CONFIG] USE_POSITION_FOR_SUCCESS={USE_POSITION_FOR_SUCCESS} USE_REWARD_FOR_SUCCESS={USE_REWARD_FOR_SUCCESS}")
print(f"[CONFIG] MAX_TRAVEL=±{MAX_TRAVEL} REST_TIME={REST_TIME} HOLD_TIME_REQUIRED={HOLD_TIME_REQUIRED} MAX_TRIAL_DURATION={MAX_TRIAL_DURATION}")
print(f"[CONFIG] SAMPLE_RATE={SAMPLE_RATE} SAMPLES_PER_BUFFER={SAMPLES_PER_BUFFER} NUM_CHANNELS={NUM_CHANNELS}")

# Initialize initial state
_enter_rest()

# ============================================================
# MAIN PROCESS FUNCTION (Bonsai hook)
# ============================================================

def process_data(data=None):
    """
    Bonsai entry point.
    - Must succeed even if neural data is None.
    - TTL may be absent.
    - Never blocks, no sleeps.
    """
    neural_buf, ttl_buf = _ingest_bonsai_input(data)

    # Optional raw saving
    ts = _now_iso_ms()

    if SAVE_NEURAL_DATA and neural_buf is not None:
        try:
            bonsai_raw_time_log.append(ts)
            bonsai_raw_log.append(np.asarray(neural_buf).copy())
        except Exception:
            # Do not crash if buffer is not array-like
            pass

    if SAVE_TTL_DATA and ttl_buf is not None:
        try:
            bonsai_ttl_time_log.append(ts)
            bonsai_ttl_log.append(np.asarray(ttl_buf).copy())
        except Exception:
            pass

    # Advance state machine
    cmd_sent, decision_val, extra = tick(neural_buf, ttl_buf)

    # Trial snapshot (always)
    trial_snapshots.append((ts, int(trial_counter), str(trial_state), int(motor_pos), int(start_target), int(active_target), bool(reward_detected)))

    # Print one clean status line per tick
    _print_status_line(cmd_sent, decision_val, extra)

    # Return a numeric output for Bonsai plotting compatibility
    # We return mean firing rate if BMI and data exists; else 0.0.
    if CONTROL_MODE == "BMI":
        try:
            return [float(np.mean(ema_fr))]
        except Exception:
            return [0.0]
    return [0.0]


# ============================================================
# FINALIZE (Bonsai calls on stop)
# ============================================================

def finalize():
    global serial_alive, arduino

    print("[FINALIZE] Saving data...")

    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)
    dt_str = h5py.string_dtype("utf-8")

    with h5py.File(fp, "w") as h5:
        # Meta group with key settings
        meta = h5.create_group("meta")
        meta.attrs["control_mode"] = str(CONTROL_MODE)
        meta.attrs["save_neural_data"] = bool(SAVE_NEURAL_DATA)
        meta.attrs["save_ttl_data"] = bool(SAVE_TTL_DATA)
        meta.attrs["expect_reward"] = bool(EXPECT_REWARD)
        meta.attrs["use_reward_for_success"] = bool(USE_REWARD_FOR_SUCCESS)
        meta.attrs["use_position_for_success"] = bool(USE_POSITION_FOR_SUCCESS)
        meta.attrs["sample_rate"] = int(SAMPLE_RATE)
        meta.attrs["samples_per_buffer"] = int(SAMPLES_PER_BUFFER)
        meta.attrs["selected_channels"] = np.array(SELECTED_CHANNELS, dtype=int)
        meta.attrs["num_channels"] = int(NUM_CHANNELS)
        meta.attrs["max_travel"] = int(MAX_TRAVEL)
        meta.attrs["position_tolerance"] = int(POSITION_TOLERANCE)
        meta.attrs["rest_time_s"] = float(REST_TIME)
        meta.attrs["hold_time_required_s"] = float(HOLD_TIME_REQUIRED)
        meta.attrs["max_trial_duration_s"] = float(MAX_TRIAL_DURATION)
        meta.attrs["min_step_interval_s"] = float(MIN_STEP_INTERVAL_S)
        meta.attrs["script"] = "Merged_RE_BMI_Trial"

        # Motor logs (always)
        motor = h5.create_group("motor")
        if position_log:
            t, p = zip(*position_log)
            motor.create_dataset("pos_t", data=np.array(t, dtype=dt_str))
            motor.create_dataset("pos", data=np.array(p, dtype=int))

        if step_log:
            t, d, p, s = zip(*step_log)
            motor.create_dataset("step_t", data=np.array(t, dtype=dt_str))
            motor.create_dataset("step_dir", data=np.array(d, dtype=int))
            motor.create_dataset("step_pos", data=np.array(p, dtype=int))
            motor.create_dataset("step_src", data=np.array(s, dtype=dt_str))

        if mode_log:
            t, m = zip(*mode_log)
            motor.create_dataset("mode_t", data=np.array(t, dtype=dt_str))
            motor.create_dataset("mode", data=np.array(m, dtype=dt_str))

        if limit_log:
            t, sym = zip(*limit_log)
            motor.create_dataset("limit_t", data=np.array(t, dtype=dt_str))
            motor.create_dataset("limit_symbol", data=np.array(sym, dtype=dt_str))

        if move_done_log:
            t = [x[0] for x in move_done_log]
            motor.create_dataset("move_done_t", data=np.array(t, dtype=dt_str))

        # Trial snapshots (always)
        trial = h5.create_group("trial")
        if trial_snapshots:
            t, c, s, p, st, at, rw = zip(*trial_snapshots)
            trial.create_dataset("t", data=np.array(t, dtype=dt_str))
            trial.create_dataset("counter", data=np.array(c, dtype=int))
            trial.create_dataset("state", data=np.array(s, dtype=dt_str))
            trial.create_dataset("motor_pos", data=np.array(p, dtype=int))
            trial.create_dataset("start_target", data=np.array(st, dtype=int))
            trial.create_dataset("active_target", data=np.array(at, dtype=int))
            trial.create_dataset("reward_detected", data=np.array(rw, dtype=np.uint8))

        # Reward events
        if reward_events:
            rg = h5.create_group("reward")
            t, det, extra = zip(*reward_events)
            rg.create_dataset("t", data=np.array(t, dtype=dt_str))
            rg.create_dataset("detected", data=np.array(det, dtype=np.uint8))
            rg.create_dataset("extra", data=np.array(extra, dtype=dt_str))

        # Bonsai raw data (optional)
        if SAVE_NEURAL_DATA and bonsai_raw_log:
            # Use a group and datasets per requirements
            bonsai_grp = h5.require_group("bonsai")
            try:
                raw = np.stack(bonsai_raw_log, axis=0)
            except Exception:
                # Fall back to object array if stacking fails
                raw = np.array(bonsai_raw_log, dtype=object)
            bonsai_grp.create_dataset("raw_data", data=raw)
            bonsai_grp.create_dataset("raw_timestamps", data=np.array(bonsai_raw_time_log, dtype=dt_str))

        # TTL data (optional)
        if SAVE_TTL_DATA and bonsai_ttl_log:
            bonsai_grp = h5.require_group("bonsai")
            try:
                ttl = np.stack(bonsai_ttl_log, axis=0)
            except Exception:
                ttl = np.array(bonsai_ttl_log, dtype=object)
            bonsai_grp.create_dataset("ttl_data", data=ttl)
            bonsai_grp.create_dataset("ttl_timestamps", data=np.array(bonsai_ttl_time_log, dtype=dt_str))

        # BMI decoder history (kept for compatibility with original BMI live script behavior)
        if CONTROL_MODE == "BMI" and fr_history:
            bmi = h5.create_group("bmi")
            bmi.create_dataset("firing_rate", data=np.array(fr_history, dtype=float))
            bmi.create_dataset("thr_hi_hist", data=np.array(thr_hi_history, dtype=float))
            bmi.create_dataset("thr_lo_hist", data=np.array(thr_lo_history, dtype=float))
            bmi.create_dataset("timestamps", data=np.array(time_history, dtype=dt_str))

    # Close serial safely
    if arduino is not None and serial_alive:
        try:
            # Put hardware in safe LOCK at shutdown
            set_mode_lock()
            time.sleep(0.05)
            serial_alive = False
            arduino.close()
        except Exception:
            pass

    arduino = None
    print(f"[FINALIZE] Saved to: {fp}")
