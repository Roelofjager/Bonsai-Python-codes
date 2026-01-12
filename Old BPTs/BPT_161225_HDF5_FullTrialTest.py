# Py file for the trial run on simulateed firing rates and motor position logging

import numpy as np
import time
import os
import h5py
from datetime import datetime
import random

# ============================================================
# --- USER SETTINGS ---
# ============================================================

NUM_CHANNELS = 2
MAX_TRAVEL = 30

# Calibration and recalibration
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
USE_ENCODER_MODE = False            # True: Rotary encoder mode, False: NeuralBMI mode
MIN_INTERVAL_S = 0.05
SLEEP_TIME_S = 0.2               # Time to sleep per processing loop iteration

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
calibrated = False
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

# Motor
motor_pos = 0
motor_history_sampled = [] # One entry per processing call  
motor_history_physical = [] # Every step taken by the motor
last_tx = 0

# ============================================================
# --- TRIAL STATE ---
# ============================================================

trial_state = "CALIBRATING"    # Possible states: "REST", "ACTIVE", "POSITIONING", "CALIBRATING"
trial_start_time = None
trial_counter = 0
trial_success = False
hold_start_time = None
last_trial_end = None

# ============================================================
# --- ARDUINO INITIALIZATION ---
# ============================================================

try:
    import serial
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)
    arduino.write(b"R\n" if USE_ENCODER_MODE else b"N\n")
except Exception as e:
    print("[SERIAL] Arduino not connected:", e)
    arduino = None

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
if arduino:
    print(f"[SERIAL] Arduino connected on {PORT} at {BAUD} baud.")
else:
    print("[SERIAL] Arduino not connected.")
if USE_ENCODER_MODE:
    print("[SERIAL] Using Rotary Encoder mode.")
else:
    print("[SERIAL] Using Neural BMI mode.")

print("===========================================================================================\n")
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
    global motor_pos, last_tx, trial_state

    trial_state = "POSITIONING"
    print("[TRIAL] POSITIONING: Moving to random start position...")

    LEFT_RANGE  = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    RIGHT_RANGE = ( int(0.25 * MAX_TRAVEL),  int(0.75 * MAX_TRAVEL))

    target = random.randint(*(LEFT_RANGE if random.random() < 0.5 else RIGHT_RANGE))
    delta = target - motor_pos

    if delta == 0:
        print("[TRIAL] Random start already at target.")
        trial_state = "ACTIVE"
        return

    cmd = "F" if delta > 0 else "B"
    n_steps = abs(delta)

    print(f"[TRIAL] Moving to random start: {motor_pos} -> {target} ({n_steps} steps)")

    for _ in range(n_steps):
        # Update internal state
        motor_pos += 1 if cmd == "F" else -1

        # Physical logging
        motor_history_physical.append(motor_pos)

        # Send to Arduino if available
        if arduino:
            try:
                arduino.write(cmd.encode("ascii"))
                last_tx = time.perf_counter()
            except Exception as e:
                print("[SERIAL][WARN] Failed to send random-start step:", e)

        # Step pacing (critical!)
        time.sleep(SLEEP_TIME_S)

    trial_state = "ACTIVE"
    print("[TRIAL] POSITIONING complete.")

    print(f"[TRIAL] Random start reached: {motor_pos}")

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
            print("\n====NEW TRIAL====")
            print(f"[TRIAL {trial_counter}] Started")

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
    global step_count, calibrated, last_recal_step
    global ema_fr, motor_pos, last_tx
    global trial_state

    # --- POSITIONING PHASE ---
    if trial_state == "POSITIONING":
        print("[STATE] POSITIONING - processing paused")
        time.sleep(SLEEP_TIME_S)
        return [float(np.mean(ema_fr))]

    # --- REST PHASE ---
    if trial_state == "REST":
        print("[STATE] REST")
        time.sleep(SLEEP_TIME_S)
        update_trial_logic()  # only checks timers
        return [float(np.mean(ema_fr))]

    step_count += 1
    fr_raw = simulate_fr()
    ema_fr = fr_raw.copy() if step_count == 1 else EMA_ALPHA * fr_raw + (1 - EMA_ALPHA) * ema_fr

    fr_history.append(ema_fr.copy())
    time_history.append(datetime.now().isoformat(timespec="milliseconds"))

    # --------------------------------------------------------
    # CALIBRATION
    # --------------------------------------------------------
    if trial_state == "CALIBRATING":
        for ch in range(NUM_CHANNELS):
            baseline_store[ch].append(ema_fr[ch])
        motor_history_physical.append(motor_pos)

        if step_count == CALIB_STEPS:

            for ch in range(NUM_CHANNELS):
                arr = np.array(baseline_store[ch])
                med = np.median(arr)
                mad = np.median(np.abs(arr - med))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd
            
            calibrated = True
            last_recal_step = step_count
            trial_state = "REST"
            print("[CALIB] Completed. Entering REST phase before ACTIVE trials.")

        thr_hi_history.append(thr_hi.copy())
        thr_lo_history.append(thr_lo.copy())
        return [float(np.mean(ema_fr))]

    # --------------------------------------------------------
    # RECALIBRATION BUFFER
    # --------------------------------------------------------
    for ch in range(NUM_CHANNELS):
        rolling_buffer[ch].append(ema_fr[ch])
        if len(rolling_buffer[ch]) > RECAL_WINDOW:
            rolling_buffer[ch].pop(0)

    if step_count - last_recal_step >= RECAL_INTERVAL:
        last_recal_step = step_count
        for ch in range(NUM_CHANNELS):
            buf = np.array(rolling_buffer[ch])
            if buf.size > 2:
                med = np.median(buf)
                mad = np.median(np.abs(buf - med))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd

    thr_hi_history.append(thr_hi.copy())
    thr_lo_history.append(thr_lo.copy())

    # --------------------------------------------------------
    # DECISION
    # --------------------------------------------------------
    votes = []
    for ch in range(NUM_CHANNELS):
        if ema_fr[ch] >= thr_hi[ch]:
            votes.append(1)
        elif ema_fr[ch] <= thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    decision = np.mean(votes)
    cmd = "F" if decision > 0 else ("B" if decision < 0 else None)

    # --------------------------------------------------------
    # MOTOR
    # --------------------------------------------------------
    previous_pos = motor_pos
    if cmd is not None and trial_state == "ACTIVE":

        now = time.perf_counter()
        if arduino and (now - last_tx) >= MIN_INTERVAL_S:
            try:
                arduino.write(cmd.encode("ascii"))
                last_tx = now

                motor_pos += 1 if cmd == "F" else -1
                motor_history_physical.append(motor_pos)

                if abs(motor_pos) > MAX_TRAVEL:
                    print("\n[SAFETY] HARD LIMIT REACHED!")
                    print(f"[SAFETY] Motor attempted to move to {motor_pos}, beyond ±{MAX_TRAVEL}.")

                    motor_pos = max(min(motor_pos, MAX_TRAVEL), -MAX_TRAVEL)

                    # IMMEDIATE HARD STOP
                    if arduino:
                        try:
                            arduino.write(b"S")
                        except:
                            pass
                            
                    finalize()
                    raise SystemExit

            except:
                pass

    # Print motor position
    print(f"[STEP {step_count}] | Firing rate: {ema_fr.round(2)} | Command: {cmd} | Motor movement: {previous_pos} -> {motor_pos}")

    # ALWAYS log motor position every step
    motor_history_sampled.append(motor_pos)

    # --------------------------------------------------------
    # TRIAL UPDATE
    # --------------------------------------------------------
    update_trial_logic()

    return [float(np.mean(ema_fr))]

# ============================================================
# --- FINALIZE ---
# ============================================================

def finalize():
    global arduino
    print("[END SIM] Finalizing and saving data...")
    fp = os.path.join(BASE_PATH, FILE_NAME)
    os.makedirs(BASE_PATH, exist_ok=True)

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
        grp_motor.create_dataset("physical_position", data=np.array(motor_history_physical))

    if arduino:
        try:
            arduino.write(b"S")
            arduino.close()
        except:
            pass

    print(f"[SAVE] Test run saved to:{fp}")
