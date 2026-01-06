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
arduino_pos = None
motor_done = True

motor_history_sampled = []
motor_history_physical = []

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

arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
time.sleep(2)

arduino.write(b"R\n" if USE_ENCODER_MODE else b"N\n")

# ============================================================
# --- STARTUP PRINT BLOCK ---
# ============================================================

print("\n" + "=" * 120)
print("=== BMI HDF5 Test Script ===")
print("=" * 120)
print("Test mode started.")
print("Simulating neural activity...\n")
print(f"[SETTINGS] Number of channels: {NUM_CHANNELS}")
print(f"[SETTINGS] Initial calibration steps: {CALIB_STEPS}")
print(f"[SETTINGS] Detection threshold: median ± {DELTA_SD} × MAD")
print(f"[SETTINGS] Travel range: ±{MAX_TRAVEL} steps from center")
print(f"[INIT] Baseline firing rate: {BASELINE_MEAN} ± {BASELINE_NOISE} Hz")
print("[INIT] Motor starting position: waiting for Arduino...")
print(f"[SERIAL] Arduino connected on {PORT} at {BAUD} baud.")
print("[SERIAL] Using Rotary Encoder mode." if USE_ENCODER_MODE else "[SERIAL] Using Neural BMI mode.")
print("=" * 120 + "\n")

# ============================================================
# --- SERIAL PARSER ---
# ============================================================

def read_arduino_messages():
    global arduino_pos, motor_done
    while arduino.in_waiting > 0:
        line = arduino.readline().decode(errors="ignore").strip()
        if line.startswith("POS:"):
            arduino_pos = int(line.split(":")[1])
        elif line == "MOVE_DONE":
            motor_done = True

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
    global trial_state, motor_done

    trial_state = "POSITIONING"
    motor_done = False

    LEFT_RANGE  = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    RIGHT_RANGE = ( int(0.25 * MAX_TRAVEL),  int(0.75 * MAX_TRAVEL))

    target = random.randint(*(LEFT_RANGE if random.random() < 0.5 else RIGHT_RANGE))
    delta = target - motor_pos

    if delta == 0:
        motor_done = True
        return

    cmd = b"F" if delta > 0 else b"B"
    for _ in range(abs(delta)):
        arduino.write(cmd)

def end_trial_sim(success):
    global trial_state, last_trial_end, trial_success
    print("\n====== TRIAL END ======")
    print("[TRIAL] SUCCESS\n" if success else "[TRIAL] FAIL\n")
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
            trial_start_time = now
            trial_counter += 1
            print(f"\n==== NEW TRIAL {trial_counter} ====")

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
    global step_count, last_recal_step, motor_pos, trial_state

    read_arduino_messages()
    if arduino_pos is not None:
        motor_pos = arduino_pos

    if trial_state == "POSITIONING":
        if motor_done:
            trial_state = "ACTIVE"
            trial_start_time = time.perf_counter()
        return [float(np.mean(ema_fr))]

    if trial_state == "REST":
        update_trial_logic()
        return [float(np.mean(ema_fr))]

    step_count += 1
    fr_raw = simulate_fr()
    ema_fr[:] = fr_raw if step_count == 1 else EMA_ALPHA * fr_raw + (1 - EMA_ALPHA) * ema_fr

    fr_history.append(ema_fr.copy())
    time_history.append(datetime.now().isoformat(timespec="milliseconds"))
    motor_history_sampled.append(motor_pos)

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
            print("[CALIB] Completed. Entering REST phase.")

        thr_hi_history.append(thr_hi.copy())
        thr_lo_history.append(thr_lo.copy())
        return [float(np.mean(ema_fr))]

    votes = []
    for ch in range(NUM_CHANNELS):
        if ema_fr[ch] >= thr_hi[ch]:
            votes.append(1)
        elif ema_fr[ch] <= thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    decision = np.mean(votes)
    if decision > 0:
        arduino.write(b"F")
    elif decision < 0:
        arduino.write(b"B")

    update_trial_logic()
    return [float(np.mean(ema_fr))]

# ============================================================
# --- FINALIZE ---
# ============================================================

def finalize():
    print("[END] Finalizing and saving data...")
    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    with h5py.File(fp, "w") as h5:
        h5.create_dataset("firing_rate", data=np.array(fr_history))
        h5.create_dataset("thr_hi_hist", data=np.array(thr_hi_history))
        h5.create_dataset("thr_lo_hist", data=np.array(thr_lo_history))
        h5.create_dataset("timestamps", data=np.string_(time_history))

        grp_motor = h5.create_group("motor")
        grp_motor.create_dataset("sampled_position", data=np.array(motor_history_sampled))
        grp_motor.create_dataset("physical_position", data=np.array(motor_history_physical))

    arduino.write(b"S")
    arduino.close()
    print(f"[SAVE] Test run saved to: {fp}")
