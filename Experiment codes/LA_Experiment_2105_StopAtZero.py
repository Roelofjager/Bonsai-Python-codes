# Py file that contains the trial implemented when the mouse is connected to the acquisition board
import numpy as np
import time
import h5py
from datetime import datetime
import random
from pathlib import Path
import os

# ============================================================
# --- USER SETTINGS ---
# ============================================================

NUM_CHANNELS = 2
MAX_TRAVEL = 15

# Calibration and recalibration
CALIB_STEPS = 100
RECAL_WINDOW = 50
RECAL_INTERVAL = 20
DELTA_SD = 1.5

# Neural simulation
BASELINE_MEAN = 80
BASELINE_NOISE = 8
EMA_ALPHA = 0.25
EVENT_PROB = 0.10
BURST_MAG = (15, 45)
DIP_MAG = (15, 45)

# Live data acquisition
SAMPLE_RATE = 20000          # Hz
SAMPLES_PER_BUFFER = 4096
THRESH_STD = 5.0             # spike detection threshold (SDs)
REFRACTORY_MS = 1.0          # ms
NOISE_SMOOTHING = 0.1        # running std EMA alpha

# Bonsai / Open Ephys buffer layout
# Confirmed from waveform inspection:
# flat order = ch0_sample0...ch0_sampleN, ch1_sample0...ch1_sampleN
RAW_BUFFER_LAYOUT = "channels_by_samples" # "channels_by_samples" or "samples_by_channels"

# Save raw buffers in canonical shape:
# n_buffers x samples_per_buffer x num_channels
SAVE_RAW_BUFFERS_AS_3D = True

# --- Channel selection (hardware IDs, e.g. Open Ephys) ---
SELECTED_CHANNELS = [9, 31]   # any length
NUM_CHANNELS = len(SELECTED_CHANNELS)

# Arduino
PORT = os.getenv("ARDUINO_PORT", "COM3")
BAUD = 115200
USE_ENCODER_MODE = False

# Safety pacing
MIN_STEP_INTERVAL_S = 0.02

# Saving
BASE_PATH = Path(os.getenv("BONSAI_RECORDINGS_PATH", "./data/recordings"))
RECORDING_SPEC = os.getenv("RECORDING_SPEC", "example_recording")
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"



# ============================================================
# --- NEURAL MODE ---
# ============================================================

SIMULATE_NEURAL_DATA = False   # True = fake firing rates, False = Bonsai buffers

# ============================================================
# --- TTL / REWARD SETTINGS ---
# ============================================================

EXPECT_TTL = False              # True if TTL stream is connected
TTL_HIGH_THRESHOLD = 0.5
TTL_DEBOUNCE_SAMPLES = 3
SAVE_TTL_DATA = False


# ============================================================
# --- RUN GATE (Bonsai Start button) ---
# ============================================================

RUN_ENABLED = False
start_pressed_time = None
start_pressed_perf = None
start_pressed_camera_frame = None
start_pressed_camera_timestamp = None
start_pressed_camera_t_perf = None

# ============================================================
# DRY RUN SWITCH
# ============================================================
DRY_RUN = False
if DRY_RUN:
    SIMULATE_NEURAL_DATA = True
    EXPECT_TTL = False  

# =============================================================
# --- DEFERRED LATCH RESET ---
# ============================================================
DEFER_LATCH_RESET = False

# =========================
# SUCCESS / REWARD SETTINGS (RE-style unified logic)
# =========================
ENABLE_REWARD = True
REWARD_FROM_ARDUINO = True   # If True, Arduino handles rewards based on its own logic. If False, Python will trigger rewards based on SUCCESS_MODE and REWARD_GATE_MODE.

SUCCESS_MODE = "POSITION"   # "POSITION" or "LICK" or "BOTH"
REWARD_GATE_MODE = "POSITION"   # "POSITION" or "LICK" or "BOTH"

LICK_WINDOW_S = 2.0


# ============================================================
# --- TRIAL PARAMETERS ---
# ============================================================

MAX_TRIAL_DURATION = 45.0
HOLD_TIME_REQUIRED = 0.0
REST_TIME = 10.0
POSITION_TOLERANCE = 0.0

# ============================================================
# --- INTERNAL STATE ---
# ============================================================

step_count = 0
last_recal_step = 0
current_raw_buffer_index = None

ema_fr = np.zeros(NUM_CHANNELS)
baseline_store = [[] for _ in range(NUM_CHANNELS)]
rolling_buffer = [[] for _ in range(NUM_CHANNELS)]

thr_hi = np.zeros(NUM_CHANNELS)
thr_lo = np.zeros(NUM_CHANNELS)
_running_std = np.zeros(NUM_CHANNELS, dtype=float)

viz_log = []
fr_history = []
thr_hi_history = []
thr_lo_history = []
time_history = []

# Raw neural buffer logging (LIVE neural mode only)
raw_neural_log = []
raw_neural_time_log = []

# Threshold logging
spike_thr_log = []
spike_thr_time_log = []
spike_crossing_time_log = []
spike_crossing_channel_log = []
spike_crossing_sample_log = []

# TTL (reward / lick port)
ttl_data_log = []
ttl_time_log = []

# Camera frame logging
camera_frame_log = []  # (frame_number, camera_timestamp, t_wall, t_perf)
latest_camera_frame_number = None
latest_camera_timestamp = None
latest_camera_t_perf = None

ttl_pulse_detected = False
last_ttl_pulse_time = None

# Reward: delivered once per trial (Python-side latch)
reward_delivered = False

# Lick detection: set True by Bonsai, latched until consumed/reset
lick_detected = False
last_lick_time = None
last_lick_time_s = None

# TTL flag
ttl_was_high = False

# Motor: Arduino is source of truth
motor_pos = 0
last_motor_pos = None
target_pos = 0

motor_history_sampled = []

# Command gating
awaiting_step = False
awaiting_goto = False
goto_target = None
last_cmd_time = 0.0
commanded_target = None    # target accepted by Arduino, but not yet confirmed by POS:

# Print header control
header_printed = False

# ============================================================
# --- NEW: EXTRA LOGGING (minimal + useful for visualizers/debugging) ---
# ============================================================

# Arduino motor events
motor_step_event_log = []   # (ts, direction_token, pos_after, src)
motor_limit_event_log = []  # (ts, symbol)

# Trial end reasons
trial_end_log = []          # (ts, trial_counter, reason) reason: "SUCCESS" or "TIMEOUT"

# ============================================================
# --- TRIAL STATE ---
# ============================================================

trial_state = "CALIBRATING"
trial_start_time = None
trial_counter = 0
trial_success = False
hold_start_time = None
last_trial_end = None

# ============================================================
# --- ARDUINO INITIALIZATION ---
# ============================================================

arduino = None
serial_alive = False
try:
    import serial
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)
    arduino.write(b"R\n" if USE_ENCODER_MODE else b"N\n")
    serial_alive = True
except Exception as e:
    print("[SERIAL] Arduino not connected:", e)
    arduino = None
    serial_alive = False

# ============================================================
# --- STARTUP PRINT BLOCK ---
# ============================================================

print("\n")
print("=====================================================================================================================================")
print("=== BMI HDF5 Test Script ===")
print("=====================================================================================================================================")
print("Test mode started.")
if SIMULATE_NEURAL_DATA:
    print("[MODE] Neural input: SIMULATED firing rates")
else:
    print("[MODE] Neural input: LIVE neural buffers (raw saved)")
if DRY_RUN:
    print("[MODE] DRY RUN mode enabled. Simulated neural data and no TTL.")
print(f"[SETTINGS] Number of channels: {NUM_CHANNELS}")
print(f"[SETTINGS] Initial calibration steps: {CALIB_STEPS}")
print(f"[SETTINGS] Recalibration every {RECAL_INTERVAL} steps")
print(f"[SETTINGS] Recalibration window length: {RECAL_WINDOW} steps")
print(f"[SETTINGS] Detection threshold: median ± {DELTA_SD} × MAD")
print(f"[SETTINGS] Travel range: ±{MAX_TRAVEL} steps from center")
print(f"[INIT] Baseline firing rate: {BASELINE_MEAN} ± {BASELINE_NOISE} Hz")
print(f"[INIT] Motor starting position (Python default): {motor_pos}")
if arduino and serial_alive:
    print(f"[SERIAL] Arduino connected on {PORT} at {BAUD} baud.")
else:
    print("[SERIAL] Arduino not connected.")
if USE_ENCODER_MODE:
    print("[SERIAL] Using Rotary Encoder mode.")
else:
    print("[SERIAL] Using Neural BMI mode.")
print("===========================================================================================\n")

# ============================================================
# --- SERIAL HELPERS ---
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

def deliver_reward() -> bool:
    """
    Trigger reward on Arduino (fixed duration handled on Arduino).
    Returns True if command was successfully written.
    """
    if not ENABLE_REWARD:
        return False

    ts = datetime.now().isoformat(timespec="milliseconds")
    ok = safe_write(b"W\n") if REWARD_FROM_ARDUINO == False else True

    print("[PY] Sent reward W" if ok else "[PY] Reward send failed")
    print((ts, "W" if ok else "W_FAIL"))

    return ok

def reward_gate_is_open(position_ok: bool, lick_ok: bool) -> bool:
    if REWARD_GATE_MODE == "POSITION":
        return position_ok
    if REWARD_GATE_MODE == "LICK":
        return lick_ok
    if REWARD_GATE_MODE == "BOTH":
        return position_ok and lick_ok
    return False

def go_to_position(target: int) -> bool:
    global awaiting_goto, goto_target, commanded_target

    cmd = f"G{int(target)}\n".encode()
    ok = safe_write(cmd)

    if ok:
        awaiting_goto = True
        goto_target = int(target)
        commanded_target = int(target)
        print(f"[PY] Sent goto G{target}")
    else:
        print(f"[PY] Failed to send goto G{target}")

    return ok

def read_arduino_messages():
    global motor_pos, last_motor_pos, awaiting_step, serial_alive
    global awaiting_goto, goto_target, commanded_target

    if not serial_alive or arduino is None:
        return

    try:
        while arduino.in_waiting > 0:
            line = arduino.readline().decode(errors="ignore").strip()
            ts = datetime.now().isoformat(timespec="milliseconds")

            if line.startswith("STEP:"):
                # Example: "STEP:F POS:12 SRC:BMI"
                # This means the move was accepted and is heading toward POS:12
                parts = line.split()

                direction_token = parts[0].split(":", 1)[1]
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

                # IMPORTANT:
                # do NOT set motor_pos here anymore
                # STEP only reports the intended destination
                if pos_val is not None:
                    commanded_target = pos_val

                awaiting_step = True

                # Log accepted step event
                motor_step_event_log.append((
                    ts,
                    direction_token,
                    pos_val if pos_val is not None else motor_pos,
                    src if src is not None else ""
                ))
                continue

            if line.startswith("POS:"):
                try:
                    pos_val = int(line.split(":", 1)[1])
                except Exception:
                    continue

                last_motor_pos = motor_pos
                motor_pos = pos_val

                # POS is the confirmed arrived position
                awaiting_step = False

                if commanded_target is not None and motor_pos == commanded_target:
                    commanded_target = None

                if awaiting_goto and goto_target is not None and motor_pos == goto_target:
                    reached = goto_target
                    awaiting_goto = False
                    goto_target = None
                    print(f"[PY] Reached goto target position: {reached}")
                continue

            if line.startswith("LIMIT:"):
                symbol = line.split(":", 1)[1]
                awaiting_step = False
                commanded_target = None
                motor_limit_event_log.append((ts, symbol))
                continue

            if line.startswith("MOVE_TO:"):
                parts = line.split()
                pos_token = parts[0].split(":", 1)[1]
                try:
                    goto_target = int(pos_token)
                    commanded_target = goto_target
                    awaiting_goto = True
                    awaiting_step = True
                except Exception:
                    goto_target = None
                    commanded_target = None
                    awaiting_step = False
                continue

            if line.startswith("MOVE_DONE"):
                awaiting_step = False

                if awaiting_goto and goto_target is not None and motor_pos == goto_target:
                    awaiting_goto = False
                    goto_target = None

                if commanded_target is not None and motor_pos == commanded_target:
                    commanded_target = None
                continue
            
            if line in ("INVALID_G_COMMAND", "TARGET_INVALID", "ALREADY_AT_TARGET"):
                print(f"[ARDUINO WARNING] {line} while waiting for goto {goto_target}")

                awaiting_step = False
                awaiting_goto = False
                commanded_target = None

                if line == "ALREADY_AT_TARGET" and goto_target is not None:
                    motor_pos = goto_target

                goto_target = None
                continue
            
            if line == "GOTO_BUSY":
                print(f"[ARDUINO WARNING] GOTO_BUSY for target {goto_target}; will retry.")
                awaiting_step = False
                awaiting_goto = False
                commanded_target = None
                goto_target = None
                continue

    except Exception:
        serial_alive = False

# ============================================================
# --- FIRING RATE SIMULATION ---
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
        fr.append(max(0, base))
    return np.array(fr)

# ============================================================
# --- LIVE DATA ACQUISITION ---
# ============================================================

def differentiate_signal(trace: np.ndarray) -> np.ndarray:
    """First derivative with preserved length."""
    trace = np.asarray(trace, dtype=np.float32)
    return np.diff(trace, prepend=trace[0])

def detect_spikes(trace_diff: np.ndarray, ch_idx: int) -> np.ndarray:
    global _running_std
    global spike_thr_log, spike_thr_time_log
    global spike_crossing_time_log, spike_crossing_channel_log, spike_crossing_sample_log
    global current_raw_buffer_index

    std_now = float(np.std(trace_diff))
    if _running_std[ch_idx] == 0.0:
        _running_std[ch_idx] = std_now
    else:
        _running_std[ch_idx] = (
            (1.0 - NOISE_SMOOTHING) * _running_std[ch_idx]
            + NOISE_SMOOTHING * std_now
        )

    thr = -THRESH_STD * _running_std[ch_idx]

    if current_raw_buffer_index is not None:
        spike_thr_log[current_raw_buffer_index][ch_idx] = thr

    crossings = np.where(
        (trace_diff[:-1] > thr) & (trace_diff[1:] <= thr)
    )[0]

    if crossings.size == 0:
        return np.array([], dtype=int)

    refractory = int(REFRACTORY_MS * SAMPLE_RATE / 1000.0)
    valid = [int(crossings[0])]
    for c in crossings[1:]:
        if int(c) - valid[-1] > refractory:
            valid.append(int(c))

    valid = np.array(valid, dtype=int)

    ts = datetime.now().isoformat(timespec="milliseconds")
    for s in valid:
        if current_raw_buffer_index is not None:
            global_sample = current_raw_buffer_index * SAMPLES_PER_BUFFER + int(s)
            spike_crossing_time_log.append(ts)
            spike_crossing_channel_log.append(ch_idx)
            spike_crossing_sample_log.append(global_sample)

    return valid

def reshape_live_buffer(data):
    """
    Convert one incoming Bonsai/Open Ephys buffer to canonical shape:

        samples_per_buffer x num_channels

    The incoming flat data is channel-major:
        ch0_sample0 ... ch0_sampleN, ch1_sample0 ... ch1_sampleN

    This function is used for BOTH online spike detection and raw saving,
    so the saved data and online algorithm always use the same reconstruction.
    """
    x = np.atleast_1d(data).astype(np.float32).ravel()
    expected = NUM_CHANNELS * SAMPLES_PER_BUFFER

    if x.size < expected:
        return None

    if x.size > expected:
        x = x[:expected]

    if RAW_BUFFER_LAYOUT == "channels_by_samples":
        # Shape: channels x samples, then transpose to samples x channels
        return x.reshape(NUM_CHANNELS, SAMPLES_PER_BUFFER).T.copy()

    elif RAW_BUFFER_LAYOUT == "samples_by_channels":
        # Shape: samples x channels
        return x.reshape(SAMPLES_PER_BUFFER, NUM_CHANNELS).copy()

    else:
        raise ValueError(f"Unknown RAW_BUFFER_LAYOUT: {RAW_BUFFER_LAYOUT}")

def compute_fr_from_data(data) -> np.ndarray:
    """
    Compute firing rate (Hz) per channel from one Bonsai buffer.
    """
    buf = reshape_live_buffer(data)

    if buf is None:
        return np.zeros(NUM_CHANNELS, dtype=float)

    buffer_duration = SAMPLES_PER_BUFFER / float(SAMPLE_RATE)

    fr_raw = np.zeros(NUM_CHANNELS, dtype=float)
    for ch in range(NUM_CHANNELS):
        trace = buf[:, ch]
        trace_diff = differentiate_signal(trace)
        spike_idx = detect_spikes(trace_diff, ch)
        fr_raw[ch] = spike_idx.size / buffer_duration

    return fr_raw

def get_firing_rate(data):
    """
    Unified firing-rate interface.
    Returns firing rate per channel, regardless of data source.
    """
    if SIMULATE_NEURAL_DATA:
        return simulate_fr()
    if data is None:
        return np.zeros(NUM_CHANNELS, dtype=float)

    return compute_fr_from_data(data)

# ============================================================
# --- TRIAL HELPERS ---
# ============================================================

def choose_random_target():
    global target_pos
    left_range = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    right_range = (int(0.25 * MAX_TRAVEL), int(0.75 * MAX_TRAVEL))
    target_pos = random.randint(*(left_range if random.random() < 0.5 else right_range))

def begin_positioning():
    global trial_state, ttl_pulse_detected, last_ttl_pulse_time
    global reward_delivered, lick_detected, last_lick_time
    global ttl_was_high, last_lick_time_s
    global trial_counter, target_pos
    global awaiting_goto, goto_target, commanded_target
    global awaiting_step, last_cmd_time

    trial_state = "POSITIONING"
    safe_write(b"T\n")

    # Reset TTL latch
    ttl_pulse_detected = False
    last_ttl_pulse_time = None

    # Reset per-trial reward + lick latches
    reward_delivered = False
    lick_detected = False
    last_lick_time = None

    ttl_was_high = False
    last_lick_time_s = None

    awaiting_goto = False
    goto_target = None
    awaiting_step = False
    last_cmd_time = 0.0
    commanded_target = None

    choose_random_target()
    print(f"\n=== NEW TRIAL #{trial_counter} ===")
    print(f"Target position: {target_pos}")

def begin_active_trial():
    global trial_state, trial_start_time, trial_success, hold_start_time
    global ttl_pulse_detected, last_ttl_pulse_time
    global reward_delivered, lick_detected, last_lick_time
    global ttl_was_high, last_lick_time_s
    global awaiting_goto, goto_target, commanded_target
    global awaiting_step, last_cmd_time

    safe_write(b"R\n" if USE_ENCODER_MODE else b"N\n")

    trial_state = "ACTIVE"
    trial_start_time = time.perf_counter()
    trial_success = False
    hold_start_time = None

    # Hard reset of TTL reward variables
    ttl_pulse_detected = False
    last_ttl_pulse_time = None

    # Also reset reward/lick latches at ACTIVE entry
    reward_delivered = False
    lick_detected = False
    last_lick_time = None

    ttl_was_high = False
    last_lick_time_s = None

    awaiting_goto = False
    goto_target = None
    awaiting_step = False
    last_cmd_time = 0.0
    commanded_target = None

def end_trial(success: bool, reason: str):
    """
    End trial and log the reason.
    Also force Python-side motor command state into a safe REST state.
    """
    global trial_state, last_trial_end, trial_success
    global awaiting_step, awaiting_goto, goto_target, commanded_target
    global target_pos

    ts = datetime.now().isoformat(timespec="milliseconds")
    trial_end_log.append((ts, trial_counter, reason))

    trial_state = "REST"
    trial_success = success
    last_trial_end = time.perf_counter()

    # Prevent one extra ACTIVE movement command after success
    target_pos = motor_pos
    awaiting_step = False
    awaiting_goto = False
    goto_target = None
    commanded_target = None

    # Tell Arduino that ACTIVE ended and force LOCK mode
    safe_write(b"a\n")
    safe_write(b"T\n")

def update_trial_logic():
    global trial_state, trial_counter
    global trial_success, hold_start_time, last_trial_end
    global ttl_pulse_detected
    global trial_start_time
    global reward_delivered, lick_detected
    global ttl_was_high, last_lick_time_s
    global DEFER_LATCH_RESET
    global awaiting_goto, goto_target, commanded_target
    global awaiting_step, target_pos

    now = time.perf_counter()

    # ------------------------------------------------------------
    # REST → POSITIONING
    # ------------------------------------------------------------
    if trial_state == "REST":
        if last_trial_end is None or (now - last_trial_end) >= REST_TIME:
            trial_counter += 1
            begin_positioning()
        return

    # ------------------------------------------------------------
    # ACTIVE: success / failure logic
    # ------------------------------------------------------------
    if trial_state == "ACTIVE":

        position_ok = abs(motor_pos) <= POSITION_TOLERANCE
        lick_recent = (
            last_lick_time_s is not None and
            (now - last_lick_time_s) <= LICK_WINDOW_S
        )

        # 1) Define success condition
        if SUCCESS_MODE == "POSITION":
            success_now = position_ok
            hold_required = True
        elif SUCCESS_MODE == "LICK":
            success_now = lick_recent
            hold_required = False
        elif SUCCESS_MODE == "BOTH":
            success_now = position_ok and lick_recent
            hold_required = True
        else:
            raise ValueError("Invalid SUCCESS_MODE")

        # 2) Success and hold logic
        if success_now:
            if hold_required:
                if not trial_success:
                    trial_success = True
                    hold_start_time = now

                # Important:
                # With HOLD_TIME_REQUIRED = 0.0, this now ends immediately
                # instead of waiting for the next process_data() call.
                if (now - hold_start_time) >= HOLD_TIME_REQUIRED:
                    if (not reward_delivered) and reward_gate_is_open(position_ok, lick_recent):
                        if deliver_reward():
                            reward_delivered = True

                    end_trial(True, f"SUCCESS_{SUCCESS_MODE}")
                    DEFER_LATCH_RESET = True
                    return

            else:
                if (not reward_delivered) and reward_gate_is_open(position_ok, lick_recent):
                    if deliver_reward():
                        reward_delivered = True

                end_trial(True, f"SUCCESS_{SUCCESS_MODE}")
                DEFER_LATCH_RESET = True
                return

        else:
            trial_success = False
            hold_start_time = None

        # ------------------------------------------------------------
        # Timeout
        # ------------------------------------------------------------
        if (now - trial_start_time) >= MAX_TRIAL_DURATION:
            end_trial(False, "TIMEOUT")

            ttl_pulse_detected = False
            lick_detected = False
            reward_delivered = False
            ttl_was_high = False
            last_lick_time_s = None

            awaiting_step = False
            awaiting_goto = False
            goto_target = None
            commanded_target = None
            target_pos = motor_pos
            return



def print_status(
    state,
    trial,
    step,
    pos,
    tgt,
    decision,
    awaiting,
    cmd,
    extra=""
):
    delta = tgt - pos

    state_str = f"[{state:<10}]"
    trial_str = f"TRIAL = {trial:3d}"
    step_str = f"STEP = {step:3d}" if step is not None else "STEP =   -"
    pos_str = f"POS = {pos:4d}"
    tgt_str = f"TGT = {tgt:4d}"
    d_str = f"D = {delta:+3d}"

    if decision is None:
        dec_str = "DEC =   NA"
    else:
        dec_str = f"DEC = {decision:+5.2f}"

    await_str = f"AWAIT = {int(awaiting)}"
    cmd_str = f"CMD = {cmd:>1}"

    # TTL / reward latch display
    rew_str = f"REW = {int(ttl_pulse_detected)}"
    lick_str = f"LICK = {int(lick_detected)}"
    deliv_str = f"DEL = {int(reward_delivered)}"

    line = (
        f"{state_str} "
        f"{trial_str} | {step_str} | {pos_str} | {tgt_str} | {d_str} | "
        f"{dec_str} | {await_str} | {rew_str} | {lick_str} | {deliv_str} | {cmd_str}"
    )

    if extra:
        line += f" | {extra}"

    print(line)

# ============================================================
# --- MOTOR STEP EXECUTION ---
# ============================================================

def step_one_toward_target() -> str:
    global awaiting_step, last_cmd_time, target_pos

    target_pos = int(np.clip(target_pos, -MAX_TRAVEL, MAX_TRAVEL))
    delta = target_pos - motor_pos

    if delta == 0:
        return "-"
    if awaiting_step:
        return "."

    now = time.perf_counter()
    if (now - last_cmd_time) < MIN_STEP_INTERVAL_S:
        return "."

    cmd = b"F\n" if delta > 0 else b"B\n"
    label = "F" if delta > 0 else "B"
    if safe_write(cmd):
        awaiting_step = True
        last_cmd_time = now
        return label
    return "X"

def start_positioning_move() -> str:
    global awaiting_goto, goto_target

    target_clipped = int(np.clip(target_pos, -MAX_TRAVEL, MAX_TRAVEL))

    if motor_pos == target_clipped:
        return "="

    if awaiting_goto:
        return "G_WAIT"

    ok = go_to_position(target_clipped)
    return f"G{target_clipped}" if ok else "G_FAIL"


# ============================================================
# Camera frame logging (Bonsai hook)
# ============================================================

def process_camera_frame(data=None):
    """
    Bonsai hook for camera metadata.
    Expects zipped Basler metadata:
    (ImageNumber, Timestamp)
    """
    global latest_camera_frame_number
    global latest_camera_timestamp
    global latest_camera_t_perf

    if data is None:
        return 0

    # Bonsai passes a .NET Tuple
    frame_number = int(data.Item1)
    camera_timestamp = int(data.Item2)

    ts_wall = datetime.now().isoformat(timespec="milliseconds")
    ts_perf = time.perf_counter()

    latest_camera_frame_number = frame_number
    latest_camera_timestamp = camera_timestamp
    latest_camera_t_perf = ts_perf

    camera_frame_log.append(
        (frame_number, camera_timestamp, ts_wall, ts_perf)
    )

    return frame_number

# ============================================================
# --- TTL BUFFER PROCESSING (Bonsai hook) ---
# ============================================================

def start_run(_=None):
    """
    Bonsai hook: call once when Start button is pressed.
    Resets full run and begins calibration cleanly.
    """
    global RUN_ENABLED, start_pressed_time
    global trial_state, trial_counter
    global step_count, last_recal_step
    global ttl_pulse_detected, reward_delivered
    global lick_detected, last_lick_time
    global header_printed
    global baseline_store, rolling_buffer
    global ema_fr, thr_hi, thr_lo, _running_std
    global ttl_was_high, last_lick_time_s, last_ttl_pulse_time
    global awaiting_step, last_cmd_time 
    global awaiting_goto, goto_target, commanded_target
    global start_pressed_perf, start_pressed_camera_frame
    global start_pressed_camera_timestamp, start_pressed_camera_t_perf
    global latest_camera_frame_number, latest_camera_timestamp, latest_camera_t_perf

    RUN_ENABLED = True
    start_pressed_time = datetime.now().isoformat(timespec="milliseconds")
    start_pressed_perf = time.perf_counter()
    start_pressed_camera_frame = latest_camera_frame_number
    start_pressed_camera_timestamp = latest_camera_timestamp
    start_pressed_camera_t_perf = latest_camera_t_perf

    # Reset trial state
    trial_state = "CALIBRATING"
    trial_counter = 0

    # Reset calibration counters
    step_count = 0
    last_recal_step = 0

    awaiting_goto = False
    goto_target = None
    awaiting_step = False
    last_cmd_time = 0.0
    commanded_target = None

    # Reset neural state
    ema_fr[:] = 0
    thr_hi[:] = 0
    thr_lo[:] = 0
    _running_std[:] = 0

    baseline_store = [[] for _ in range(NUM_CHANNELS)]
    rolling_buffer = [[] for _ in range(NUM_CHANNELS)]

    # Reset reward / lick latches
    ttl_pulse_detected = False
    reward_delivered = False
    lick_detected = False
    last_lick_time = None

    ttl_was_high = False
    last_lick_time_s = None
    last_ttl_pulse_time = None

    header_printed = False

    print("\n[RUN] Start pressed. Calibration beginning.\n")
    print(f"[RUN] Start frame = {start_pressed_camera_frame}")
    print(f"[RUN] Start camera timestamp = {start_pressed_camera_timestamp}")


def process_ttl(data):
    global ttl_pulse_detected, last_ttl_pulse_time
    global lick_detected, last_lick_time, last_lick_time_s
    global ttl_was_high
    global trial_state

    if not EXPECT_TTL:
        return

    if data is None:
        return

    arr = np.asarray(data)
    if arr.ndim != 1:
        return

    ts = datetime.now().isoformat(timespec="milliseconds")

    if SAVE_TTL_DATA:
        ttl_data_log.append(arr.copy())
        ttl_time_log.append(ts)

    high_count = int(np.sum(arr >= TTL_HIGH_THRESHOLD))
    buffer_is_high = (high_count >= TTL_DEBOUNCE_SAMPLES)

    new_pulse = (buffer_is_high and not ttl_was_high)
    ttl_was_high = buffer_is_high

    if not new_pulse:
        return

    if trial_state != "ACTIVE":
        return

    if not lick_detected:
        print("[LICK] Detected from TTL")

    lick_detected = True
    last_lick_time = ts
    last_lick_time_s = time.perf_counter()

    ttl_pulse_detected = True
    last_ttl_pulse_time = ts



# ============================================================
# --- MAIN PROCESS FUNCTION ---
# ============================================================

def process_data(data=None):
    global step_count, last_recal_step, target_pos, ema_fr
    global header_printed
    global trial_state, trial_counter, awaiting_step
    global RUN_ENABLED
    global ttl_was_high, DEFER_LATCH_RESET
    global ttl_pulse_detected, last_ttl_pulse_time, lick_detected, last_lick_time, reward_delivered
    global awaiting_goto, goto_target
    global current_raw_buffer_index
    # ------------------------------------------------------------
    # Always read Arduino first
    # ------------------------------------------------------------
    read_arduino_messages()

    # NEW
    if data is None:
        if not RUN_ENABLED:
            if not header_printed:
                print("\n" + "=" * 91)
                print("Waiting for Start... (press the Start button (S) in Bonsai to begin)")
                print("Warning: only press S after the ScanConnectedAmplifiers calibration message coming from the acquisition board in this terminal.")
                print("This will take around 50 seconds. If the message doesn't appear, restarting Bonsai until it works is the most straightforward approach.")
                print("When ending the simulation, it is necessary to press the 'End' button in Bonsai to trigger the finalize() function and save the data collected so far. If you just stop the script without pressing 'End', the data will be lost.")
                print("=" * 91 + "\n")
                
                header_printed = True
            return [0.0]


    # ------------------------------------------------------------
    # Raw neural data logging (LIVE mode only)
    # ------------------------------------------------------------
    if (not SIMULATE_NEURAL_DATA) and (data is not None):
        buf_check = reshape_live_buffer(data)

        if buf_check is not None:
            ts_raw = datetime.now().isoformat(timespec="milliseconds")

            if SAVE_RAW_BUFFERS_AS_3D:
                # Save as canonical samples x channels
                raw_neural_log.append(buf_check.copy())
            else:
                # Optional legacy flat saving, not recommended
                raw_neural_log.append(buf_check.reshape(-1).copy())

            raw_neural_time_log.append(ts_raw)

            spike_thr_log.append([np.nan] * NUM_CHANNELS)
            spike_thr_time_log.append(ts_raw)

            current_raw_buffer_index = len(raw_neural_log) - 1
        else:
            current_raw_buffer_index = None

    cmd_sent = "-"
    decision_val = None
    extra = ""

    # ------------------------------------------------------------
    # Initialize visualization snapshot (one per call)
    # ------------------------------------------------------------
    ts_viz = datetime.now().isoformat(timespec="milliseconds")

    viz_snapshot = {
        "ts": ts_viz,  # NEW: per-call timestamp for viz axis
        "trial_state": trial_state,
        "trial_counter": trial_counter,
        "motor_pos": motor_pos,
        "target_pos": target_pos,
        "ema_fr": ema_fr.copy(),
        "thr_hi": thr_hi.copy(),
        "thr_lo": thr_lo.copy(),
        "decision": 0.0,
        "cmd": "-",
        "awaiting_step": awaiting_step,
        "awaiting_goto": awaiting_goto,
        "ttl_pulse_detected": ttl_pulse_detected,
        "lick_detected": lick_detected,
        "last_lick_time": last_lick_time if last_lick_time is not None else "",
        "reward_delivered": reward_delivered,
        "current_raw_buffer_index": current_raw_buffer_index,
    }

    # ------------------------------------------------------------
    # Print header once
    # ------------------------------------------------------------
    if not header_printed:
        print("STATE      TRIAL | STEP | POS  | TGT  | D   | DEC    | AWAIT | REW | LICK | DEL | CMD")
        print("--------------------------------------------------------------------------------------")
        header_printed = True

    # ------------------------------------------------------------
    # Update trial logic (REST / ACTIVE only)
    # ------------------------------------------------------------
    prev_trial_counter = trial_counter
    if trial_state in ("REST", "ACTIVE"):
        update_trial_logic()

    if trial_counter != prev_trial_counter:
        print("")

    # ------------------------------------------------------------
    # POSITIONING
    # ------------------------------------------------------------
    if trial_state == "POSITIONING":
        cmd_sent = start_positioning_move()

        if motor_pos == target_pos and not awaiting_goto:
            begin_active_trial()
            safe_write(b"A\n")
            extra = "enterACTIVE"

        print_status(
            state="POSITIONING",
            trial=trial_counter,
            step=None,
            pos=motor_pos,
            tgt=target_pos,
            decision=None,
            awaiting=awaiting_step,
            cmd=cmd_sent,
            extra=extra
        )

        viz_snapshot["cmd"] = cmd_sent
        viz_snapshot["trial_state"] = trial_state
        viz_snapshot["awaiting_step"] = awaiting_step
        viz_snapshot["ttl_pulse_detected"] = ttl_pulse_detected
        viz_snapshot["lick_detected"] = lick_detected
        viz_snapshot["last_lick_time"] = last_lick_time if last_lick_time is not None else ""
        viz_snapshot["reward_delivered"] = reward_delivered
        viz_snapshot["awaiting_goto"] = awaiting_goto

        viz_log.append(viz_snapshot)
        return [float(np.mean(ema_fr))]

    # ------------------------------------------------------------
    # REST
    # ------------------------------------------------------------
    if trial_state == "REST":
        print_status(
            state="REST",
            trial=trial_counter,
            step=None,
            pos=motor_pos,
            tgt=target_pos,
            decision=None,
            awaiting=awaiting_step,
            cmd=cmd_sent
        )

        viz_snapshot["awaiting_step"] = awaiting_step
        viz_snapshot["ttl_pulse_detected"] = ttl_pulse_detected
        viz_snapshot["lick_detected"] = lick_detected
        viz_snapshot["last_lick_time"] = last_lick_time if last_lick_time is not None else ""
        viz_snapshot["reward_delivered"] = reward_delivered
        viz_snapshot["trial_state"] = trial_state
        viz_snapshot["awaiting_goto"] = awaiting_goto

        viz_log.append(viz_snapshot)
        return [float(np.mean(ema_fr))]

    # ------------------------------------------------------------
    # ACTIVE or CALIBRATING: simulate firing rates
    # ------------------------------------------------------------
    step_count += 1
    fr_raw = get_firing_rate(data)
    ema_fr[:] = fr_raw if step_count == 1 else (
        EMA_ALPHA * fr_raw + (1 - EMA_ALPHA) * ema_fr
    )

    fr_history.append(ema_fr.copy())
    time_history.append(datetime.now().isoformat(timespec="milliseconds"))
    motor_history_sampled.append(motor_pos)

    # ------------------------------------------------------------
    # CALIBRATING
    # ------------------------------------------------------------
    if trial_state == "CALIBRATING":
        for ch in range(NUM_CHANNELS):
            baseline_store[ch].append(float(ema_fr[ch]))

        if step_count == CALIB_STEPS:
            for ch in range(NUM_CHANNELS):
                arr = np.array(baseline_store[ch], dtype=float)
                med = np.median(arr)
                mad = np.median(np.abs(arr - med))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd

            last_recal_step = step_count
            trial_state = "REST"
            extra = "calibDONE"

        thr_hi_history.append(thr_hi.copy())
        thr_lo_history.append(thr_lo.copy())

        print_status(
            state="CALIB",
            trial=trial_counter,
            step=step_count,
            pos=motor_pos,
            tgt=target_pos,
            decision=None,
            awaiting=awaiting_step,
            cmd=cmd_sent,
            extra=extra
        )

        viz_snapshot["ttl_pulse_detected"] = ttl_pulse_detected
        viz_snapshot["lick_detected"] = lick_detected
        viz_snapshot["last_lick_time"] = last_lick_time if last_lick_time is not None else ""
        viz_snapshot["reward_delivered"] = reward_delivered
        viz_snapshot["trial_state"] = trial_state
        viz_log.append(viz_snapshot)
        return [float(np.mean(ema_fr))]

    # ------------------------------------------------------------
    # RECALIBRATION
    # ------------------------------------------------------------
    for ch in range(NUM_CHANNELS):
        rolling_buffer[ch].append(float(ema_fr[ch]))
        if len(rolling_buffer[ch]) > RECAL_WINDOW:
            rolling_buffer[ch].pop(0)

    if (step_count - last_recal_step) >= RECAL_INTERVAL:
        last_recal_step = step_count
        for ch in range(NUM_CHANNELS):
            buf = np.array(rolling_buffer[ch], dtype=float)
            if buf.size > 2:
                med = np.median(buf)
                mad = np.median(np.abs(buf - med))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd

    thr_hi_history.append(thr_hi.copy())
    thr_lo_history.append(thr_lo.copy())

    # ------------------------------------------------------------
    # ACTIVE: decision + movement
    # Bidirectional opponent-channel decoder:
    #
    # Channel 0:
    #   high firing -> positive movement
    #   low firing  -> negative movement
    #
    # Channel 1:
    #   high firing -> negative movement
    #   low firing  -> positive movement
    # ------------------------------------------------------------

    votes = []

    if NUM_CHANNELS >= 1:
        if ema_fr[0] >= thr_hi[0]:
            votes.append(1)
        elif ema_fr[0] <= thr_lo[0]:
            votes.append(-1)
        else:
            votes.append(0)

    if NUM_CHANNELS >= 2:
        if ema_fr[1] >= thr_hi[1]:
            votes.append(-1)
        elif ema_fr[1] <= thr_lo[1]:
            votes.append(1)
        else:
            votes.append(0)

    decision_val = float(np.mean(votes)) if len(votes) > 0 else 0.0

    if not awaiting_step and not awaiting_goto:
        if decision_val > 0:
            target_pos += 1
        elif decision_val < 0:
            target_pos -= 1

    cmd_sent = step_one_toward_target()

    print_status(
        state="ACTIVE",
        trial=trial_counter,
        step=step_count,
        pos=motor_pos,
        tgt=target_pos,
        decision=decision_val,
        awaiting=awaiting_step,
        cmd=cmd_sent
    )

    viz_snapshot.update({
        "decision": decision_val,
        "cmd": cmd_sent,
        "trial_state": trial_state,
        "ema_fr": ema_fr.copy(),
        "thr_hi": thr_hi.copy(),
        "thr_lo": thr_lo.copy(),
        "target_pos": target_pos,
        "awaiting_step": awaiting_step,
        "trial_counter": trial_counter,
        "ttl_pulse_detected": ttl_pulse_detected,
        "lick_detected": lick_detected,
        "last_lick_time": last_lick_time if last_lick_time is not None else "",
        "reward_delivered": reward_delivered,
        "awaiting_goto": awaiting_goto
    })

    viz_log.append(viz_snapshot)

    if DEFER_LATCH_RESET:
        # Reset latches after logging to ensure the state is captured in the viz
        ttl_pulse_detected = False
        lick_detected = False
        ttl_was_high = False
        reward_delivered = False
        DEFER_LATCH_RESET = False
    
    return [float(np.mean(ema_fr))]

# ============================================================
# --- FINALIZE ---
# ============================================================

def finalize():
    global serial_alive, arduino

    print("[FINALIZE] Saving data...")

    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    with h5py.File(fp, "w") as h5:
        meta = h5.create_group("meta")
        meta.attrs["sample_rate"] = SAMPLE_RATE
        meta.attrs["samples_per_buffer"] = SAMPLES_PER_BUFFER
        meta.attrs["selected_channels"] = SELECTED_CHANNELS
        meta.attrs["num_channels"] = NUM_CHANNELS
        meta.attrs["script"] = "BMI_Live_Acquisition"
        meta.attrs["max_travel"] = MAX_TRAVEL  
        meta.attrs["simulate_neural_data"] = SIMULATE_NEURAL_DATA
        meta.attrs["neural_control_source"] = (
            "SIMULATED_FR" if SIMULATE_NEURAL_DATA else "LIVE_NEURAL_BUFFERS"
        )
        meta.attrs["enable_reward"] = ENABLE_REWARD
        meta.attrs["reward_gate_mode"] = REWARD_GATE_MODE
        meta.attrs["position_tolerance"] = POSITION_TOLERANCE
        meta.attrs["hold_time_required"] = HOLD_TIME_REQUIRED
        meta.attrs["max_trial_duration"] = MAX_TRIAL_DURATION
        meta.attrs["rest_time"] = REST_TIME
        meta.attrs["reward_from_arduino"] = REWARD_FROM_ARDUINO 
        meta.attrs["success_mode"] = SUCCESS_MODE
        meta.attrs["raw_neural_saved"] = not SIMULATE_NEURAL_DATA
        meta.attrs["expect_ttl"] = EXPECT_TTL
        meta.attrs["ttl_high_threshold"] = TTL_HIGH_THRESHOLD
        meta.attrs["ttl_debounce_samples"] = TTL_DEBOUNCE_SAMPLES
        meta.attrs["dry_run"] = DRY_RUN
        meta.attrs["reward_gate_mode"] = REWARD_GATE_MODE
        meta.attrs["raw_buffer_layout"] = RAW_BUFFER_LAYOUT
        meta.attrs["raw_buffer_saved_shape"] = (
            "samples_by_channels_3d" if SAVE_RAW_BUFFERS_AS_3D else "flat_after_canonical_reshape"
        )

        run = h5.create_group("run")
        run.attrs["start_pressed_time"] = start_pressed_time if start_pressed_time is not None else ""
        run.attrs["start_pressed_perf"] = start_pressed_perf if start_pressed_perf is not None else np.nan
        run.attrs["start_pressed_camera_frame"] = start_pressed_camera_frame if start_pressed_camera_frame is not None else -1
        run.attrs["start_pressed_camera_timestamp"] = start_pressed_camera_timestamp if start_pressed_camera_timestamp is not None else -1
        run.attrs["start_pressed_camera_t_perf"] = start_pressed_camera_t_perf if start_pressed_camera_t_perf is not None else np.nan

        h5.create_dataset("firing_rate", data=np.array(fr_history))
        h5.create_dataset("thr_hi_hist", data=np.array(thr_hi_history))
        h5.create_dataset("thr_lo_hist", data=np.array(thr_lo_history))

        dt = h5py.string_dtype(encoding="utf-8")
        h5.create_dataset("timestamps", data=np.array(time_history, dtype=dt))

        grp_motor = h5.create_group("motor")
        grp_motor.create_dataset("sampled_position", data=np.array(motor_history_sampled, dtype=int))

        # NEW: persist Arduino motor events
        if motor_step_event_log:
            t_s, d_s, p_s, src_s = zip(*motor_step_event_log)
            grp_motor.create_dataset("step_t", data=np.array(t_s, dtype=dt))
            grp_motor.create_dataset("step_dir", data=np.array(d_s, dtype=dt))   # "F" / "B"
            grp_motor.create_dataset("step_pos", data=np.array(p_s, dtype=int))
            grp_motor.create_dataset("step_src", data=np.array(src_s, dtype=dt))

        if motor_limit_event_log:
            t_l, sym_l = zip(*motor_limit_event_log)
            grp_motor.create_dataset("limit_t", data=np.array(t_l, dtype=dt))
            grp_motor.create_dataset("limit_symbol", data=np.array(sym_l, dtype=dt))  # "+" / "-"

        # NEW: persist trial end reasons
        if trial_end_log:
            grp_trial = h5.create_group("trial")
            t_e, c_e, r_e = zip(*trial_end_log)
            grp_trial.create_dataset("end_t", data=np.array(t_e, dtype=dt))
            grp_trial.create_dataset("end_counter", data=np.array(c_e, dtype=int))
            grp_trial.create_dataset("end_reason", data=np.array(r_e, dtype=dt))

        grp_neural = h5.require_group("neural")

        if spike_thr_log:
            grp_neural.create_dataset(
                "spike_threshold",
                data=np.array(spike_thr_log, dtype=float)
            )

            dt_spk = h5py.string_dtype(encoding="utf-8")
            grp_neural.create_dataset(
                "spike_threshold_timestamps",
                data=np.array(spike_thr_time_log, dtype=dt_spk)
            )
        if spike_crossing_sample_log:
            grp_neural.create_dataset(
                "spike_crossing_time",
                data=np.array(spike_crossing_time_log, dtype=dt)
            )
            grp_neural.create_dataset(
                "spike_crossing_channel",
                data=np.array(spike_crossing_channel_log, dtype=int)
            )
            grp_neural.create_dataset(
                "spike_crossing_sample",
                data=np.array(spike_crossing_sample_log, dtype=int)
            )

        grp_viz = h5.create_group("viz")
        # NEW: aligned timestamps for every viz snapshot
        dt_viz = h5py.string_dtype(encoding="utf-8")
        grp_viz.create_dataset(
            "timestamps",
            data=np.array([v["ts"] for v in viz_log], dtype=dt_viz)
        )
        grp_viz.create_dataset("motor_pos", data=[v["motor_pos"] for v in viz_log])
        grp_viz.create_dataset("target_pos", data=[v["target_pos"] for v in viz_log])
        grp_viz.create_dataset("decision", data=[v["decision"] for v in viz_log])
        grp_viz.create_dataset("awaiting_step", data=[int(v["awaiting_step"]) for v in viz_log])
        grp_viz.create_dataset("awaiting_goto", data=[int(v["awaiting_goto"]) for v in viz_log])
        grp_viz.create_dataset("trial_counter", data=[v["trial_counter"] for v in viz_log])
        grp_viz.create_dataset("trial_state", data=[v["trial_state"] for v in viz_log], dtype=dt)
        grp_viz.create_dataset("ema_fr", data=np.array([v["ema_fr"] for v in viz_log]))
        grp_viz.create_dataset("thr_hi", data=np.array([v["thr_hi"] for v in viz_log]))
        grp_viz.create_dataset("thr_lo", data=np.array([v["thr_lo"] for v in viz_log]))
        grp_viz.create_dataset("current_raw_buffer_index", data=np.array([-1 if v["current_raw_buffer_index"] is None else int(v["current_raw_buffer_index"]) for v in viz_log], dtype=int))

        # NEW: keep viz in sync with what's printed/used
        grp_viz.create_dataset("cmd", data=np.array([v["cmd"] for v in viz_log], dtype=dt))
        grp_viz.create_dataset("ttl_pulse_detected", data=[int(v["ttl_pulse_detected"]) for v in viz_log])
        grp_viz.create_dataset("lick_detected", data=[int(v["lick_detected"]) for v in viz_log])
        grp_viz.create_dataset("last_lick_time", data=np.array([v["last_lick_time"] for v in viz_log], dtype=dt))
        grp_viz.create_dataset("reward_delivered", data=[int(v["reward_delivered"]) for v in viz_log])

        # ------------------------------------------------------------
        # Raw neural data (only if LIVE neural mode)
        # ------------------------------------------------------------
        if (not SIMULATE_NEURAL_DATA) and raw_neural_log:
            raw = np.stack(raw_neural_log, axis=0)
            grp_neural.create_dataset("raw_buffers", data=raw)

            dt2 = h5py.string_dtype(encoding="utf-8")
            grp_neural.create_dataset(
                "raw_timestamps",
                data=np.array(raw_neural_time_log, dtype=dt2)
            )

        # ------------------------------------------------------------
        # TTL data
        # ------------------------------------------------------------
        if SAVE_TTL_DATA and ttl_data_log:
            ttl = np.stack(ttl_data_log, axis=0)
            h5.create_dataset("ttl/data", data=ttl)

            dt3 = h5py.string_dtype(encoding="utf-8")
            h5.create_dataset(
                "ttl/timestamps",
                data=np.array(ttl_time_log, dtype=dt3)
            ) 

        # ------------------------------------------------------------
        # Camera frame metadata
        # ------------------------------------------------------------
        if camera_frame_log:
            fnum, cts, twall, tperf = zip(*camera_frame_log)

            cam = h5.create_group("camera")
            cam.create_dataset("frame_number", data=np.array(fnum, dtype=int))
            cam.create_dataset("camera_timestamp", data=np.array(cts, dtype=np.int64))
            cam.create_dataset("t_wall", data=np.array(twall, dtype=dt))
            cam.create_dataset("t_perf", data=np.array(tperf))

    if arduino is not None and serial_alive:
        try:
            serial_alive = False
            arduino.write(b"T\n")
            time.sleep(0.05)
            arduino.close()
        except Exception:
            pass

    arduino = None
    print(f"[FINALIZE] Saved to: {fp}")
