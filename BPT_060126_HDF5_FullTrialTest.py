# Py file for the trial run on simulated firing rates and motor position logging

import numpy as np
import time
import os
import h5py
from datetime import datetime
import random
import serial

# ============================================================
# --- USER SETTINGS ---
# ============================================================

NUM_CHANNELS = 2
MAX_TRAVEL = 30

# Calibration
CALIB_STEPS = 30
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

# Arduino
PORT = "COM3"
BAUD = 115200
USE_ENCODER_MODE = False

# Saving
BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

# ============================================================
# --- TRIAL PARAMETERS ---
# ============================================================

MAX_TRIAL_DURATION = 45.0
HOLD_TIME_REQUIRED = 1.0
REST_TIME = 10.0
POSITION_TOLERANCE = 2

# ============================================================
# --- INTERNAL STATE ---
# ============================================================

step_count = 0
last_recal_step = 0

ema_fr = np.zeros(NUM_CHANNELS)
baseline_store = [[] for _ in range(NUM_CHANNELS)]
rolling_buffer = [[] for _ in range(NUM_CHANNELS)]

thr_hi = np.zeros(NUM_CHANNELS)
thr_lo = np.zeros(NUM_CHANNELS)

fr_history = []
thr_hi_history = []
thr_lo_history = []
time_history = []

# Motor (Arduino-owned)
motor_pos = 0
target_pos = 0

motor_history_sampled = []

# ============================================================
# --- TRIAL STATE ---
# ============================================================

trial_state = "CALIBRATING"  # CALIBRATING | REST | POSITIONING | ACTIVE
trial_start_time = None
trial_counter = 0
trial_success = False
hold_start_time = None
last_trial_end = None

# ============================================================
# --- ARDUINO INITIALIZATION ---
# ============================================================

try:
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)
    arduino.write(b"R\n" if USE_ENCODER_MODE else b"N\n")
    serial_alive = True
except Exception:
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
print("Simulating neural activity...\n")
print(f"[SETTINGS] Number of channels: {NUM_CHANNELS}")
print(f"[SETTINGS] Initial calibration steps: {CALIB_STEPS}")
print(f"[SETTINGS] Recalibration every {RECAL_INTERVAL} steps")
print(f"[SETTINGS] Recalibration window length: {RECAL_WINDOW} steps")
print(f"[SETTINGS] Detection threshold: median ± {DELTA_SD} × MAD")
print(f"[SETTINGS] Travel range: ±{MAX_TRAVEL} steps from center")
print(f"[INIT] Baseline firing rate: {BASELINE_MEAN} ± {BASELINE_NOISE} Hz")
print(f"[INIT] Motor starting position: {motor_pos}")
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
# --- SERIAL PARSER ---
# ============================================================

def read_arduino():
    global motor_pos, serial_alive
    if not serial_alive or arduino is None:
        return
    try:
        while arduino.in_waiting > 0:
            line = arduino.readline().decode(errors="ignore").strip()
            if line.startswith("POS:"):
                motor_pos = int(line.split(":")[1])
    except OSError:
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
# --- TRIAL HELPERS ---
# ============================================================

def move_to_random_start():
    global trial_state, target_pos

    trial_state = "POSITIONING"

    LEFT_RANGE  = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    RIGHT_RANGE = ( int(0.25 * MAX_TRAVEL),  int(0.75 * MAX_TRAVEL))

    target_pos = random.randint(*(LEFT_RANGE if random.random() < 0.5 else RIGHT_RANGE))

def end_trial_sim(success):
    global trial_state, last_trial_end, trial_success
    trial_state = "REST"
    trial_success = False
    last_trial_end = time.perf_counter()

def update_trial_logic():
    global trial_state, trial_start_time, trial_counter
    global trial_success, hold_start_time

    now = time.perf_counter()

    if trial_state == "REST":
        if last_trial_end is None or (now - last_trial_end) >= REST_TIME:
            move_to_random_start()
            trial_counter += 1

    elif trial_state == "ACTIVE":
        if abs(motor_pos) <= POSITION_TOLERANCE:
            if not trial_success:
                trial_success = True
                hold_start_time = now
            elif (now - hold_start_time) >= HOLD_TIME_REQUIRED:
                end_trial_sim(success=True)
        else:
            trial_success = False

        if (now - trial_start_time) >= MAX_TRIAL_DURATION:
            end_trial_sim(success=False)

# ============================================================
# --- MAIN PROCESS FUNCTION ---
# ============================================================

def process_data(dummy=None):
    global step_count, last_recal_step, trial_state, trial_start_time
    global target_pos

    read_arduino()

    status = ""
    cmd_sent = "-"
    decision_val = 0.0

    # --------------------------------------------------------
    # POSITIONING
    # --------------------------------------------------------
    if trial_state == "POSITIONING":
        delta = target_pos - motor_pos
        if delta > 0:
            arduino.write(b"F")
            cmd_sent = "F"
        elif delta < 0:
            arduino.write(b"B")
            cmd_sent = "B"
        else:
            trial_state = "ACTIVE"
            trial_start_time = time.perf_counter()

        status = f"[POSITIONING] POS={motor_pos} | TGT={target_pos}"

        print(f"{status} | CMD={cmd_sent}")
        return [float(np.mean(ema_fr))]

    # --------------------------------------------------------
    # REST
    # --------------------------------------------------------
    if trial_state == "REST":
        update_trial_logic()
        status = "[REST]"
        print(f"{status} | CMD={cmd_sent}")
        return [float(np.mean(ema_fr))]

    # --------------------------------------------------------
    # ACTIVE / CALIBRATION
    # --------------------------------------------------------
    step_count += 1
    fr_raw = simulate_fr()
    ema_fr[:] = fr_raw if step_count == 1 else EMA_ALPHA * fr_raw + (1 - EMA_ALPHA) * ema_fr

    fr_history.append(ema_fr.copy())
    time_history.append(datetime.now().isoformat(timespec="milliseconds"))
    motor_history_sampled.append(motor_pos)

    # --------------------------------------------------------
    # CALIBRATION
    # --------------------------------------------------------
    if trial_state == "CALIBRATING":
        for ch in range(NUM_CHANNELS):
            baseline_store[ch].append(ema_fr[ch])

        if step_count == CALIB_STEPS:
            for ch in range(NUM_CHANNELS):
                arr = np.array(baseline_store[ch])
                med = np.median(arr)
                mad = np.median(np.abs(arr - med))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd

            trial_state = "REST"
            last_recal_step = step_count

        status = f"[CALIB] STEP={step_count} | FR={ema_fr.round(2)} | POS={motor_pos}"
        print(f"{status} | CMD={cmd_sent}")
        return [float(np.mean(ema_fr))]

    # --------------------------------------------------------
    # DECISION (ACTIVE)
    # --------------------------------------------------------
    votes = []
    for ch in range(NUM_CHANNELS):
        if ema_fr[ch] >= thr_hi[ch]:
            votes.append(1)
        elif ema_fr[ch] <= thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    decision_val = np.mean(votes)

    if decision_val > 0:
        target_pos += 1
    elif decision_val < 0:
        target_pos -= 1

    status = (
        f"[ACTIVE] step={step_count} "
        f"FR={ema_fr.round(2)} "
        f"pos={motor_pos} tgt={target_pos} "
        f"dec={decision_val:+.2f}"
    )

    update_trial_logic()
    print(f"{status} cmd={cmd_sent}")

    return [float(np.mean(ema_fr))]

# ============================================================
# --- FINALIZE ---
# ============================================================

def finalize():
    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    with h5py.File(fp, "w") as h5:
        h5.create_dataset("firing_rate", data=np.array(fr_history))
        h5.create_dataset("thr_hi_hist", data=np.array(thr_hi_history))
        h5.create_dataset("thr_lo_hist", data=np.array(thr_lo_history))
        h5.create_dataset(
            "timestamps",
            data=np.array([t.encode() for t in time_history], dtype=h5py.string_dtype())
        )

        grp_motor = h5.create_group("motor")
        grp_motor.create_dataset("sampled_position", data=np.array(motor_history_sampled))

    if arduino and serial_alive:
        try:
            arduino.write(b"S")
            time.sleep(0.05)
            arduino.close()
        except Exception:
            pass
    print(f"[FINALIZE] Data saved to: {fp}")