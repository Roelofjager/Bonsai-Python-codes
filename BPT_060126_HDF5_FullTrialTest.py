# Py file for the trial run on simulated firing rates and motor position logging
# Arduino-owned motor position + verbose state prints (calib/rest/positioning/active)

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

# IMPORTANT: pacing for serial bursts (random positioning)
POSITION_CMD_PACE_S = 0.005  # 5 ms prevents serial buffer overflow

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
motor_pos = 0                 # last known Arduino position
arduino_pos = None            # latest parsed POS:<int>
motor_done = True             # set True upon MOVE_DONE from Arduino
target_pos = 0                # target during POSITIONING

motor_history_sampled = []    # one per process_data call (or per ACTIVE/CALIB tick)
motor_history_physical = []   # every Arduino-reported POS change (ground truth)

# ============================================================
# --- TRIAL STATE ---
# ============================================================

trial_state = "CALIBRATING"   # CALIBRATING | REST | POSITIONING | ACTIVE
trial_start_time = None
trial_counter = 0
trial_success = False
hold_start_time = None
last_trial_end = None

# For nicer printing: only print state banners when state changes
_last_printed_state = None

# ============================================================
# --- ARDUINO INITIALIZATION ---
# ============================================================

try:
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)
    arduino.write(b"R\n" if USE_ENCODER_MODE else b"N\n")
except Exception as e:
    print("[SERIAL] Arduino not connected:", e)
    arduino = None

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
if arduino:
    print(f"[SERIAL] Arduino connected on {PORT} at {BAUD} baud.")
else:
    print("[SERIAL] Arduino not connected.")
print("[SERIAL] Using Rotary Encoder mode." if USE_ENCODER_MODE else "[SERIAL] Using Neural BMI mode.")
print("=" * 120 + "\n")

# ============================================================
# --- SERIAL PARSER ---
# ============================================================

def read_arduino_messages():
    """
    Parses Arduino messages:
      - POS:<int>      -> updates arduino_pos (and motor_history_physical)
      - MOVE_DONE      -> sets motor_done True
    """
    global arduino_pos, motor_done, motor_pos, motor_history_physical

    if arduino is None:
        return

    while arduino.in_waiting > 0:
        line = arduino.readline().decode(errors="ignore").strip()
        if not line:
            continue

        if line.startswith("POS:"):
            try:
                new_pos = int(line.split(":")[1])
                arduino_pos = new_pos
                motor_pos = new_pos
                motor_history_physical.append(new_pos)
            except Exception:
                pass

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
    """
    Start positioning to a random target. Sends a burst of F/B commands to Arduino.
    We do NOT update motor_pos here. Arduino will report POS updates + MOVE_DONE.
    """
    global trial_state, motor_done, target_pos

    if arduino is None:
        # Still update state so the script doesn't hang, but you won't move physically.
        trial_state = "ACTIVE"
        return

    trial_state = "POSITIONING"
    motor_done = False

    LEFT_RANGE  = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    RIGHT_RANGE = ( int(0.25 * MAX_TRAVEL),  int(0.75 * MAX_TRAVEL))

    target_pos = random.randint(*(LEFT_RANGE if random.random() < 0.5 else RIGHT_RANGE))
    delta = target_pos - motor_pos

    print(f"[POSITIONING] Target position: {target_pos} (current: {motor_pos})")

    if delta == 0:
        motor_done = True
        return

    cmd = b"F" if delta > 0 else b"B"
    for _ in range(abs(delta)):
        arduino.write(cmd)
        time.sleep(POSITION_CMD_PACE_S)

def end_trial_sim(success):
    global trial_state, last_trial_end, trial_success
    print("\n====== TRIAL END ======")
    print("[TRIAL] SUCCESS\n" if success else "[TRIAL] FAIL\n")
    trial_state = "REST"
    trial_success = False
    last_trial_end = time.perf_counter()

def update_trial_logic():
    """
    Called regularly (from REST and ACTIVE paths).
    Transitions:
      REST -> POSITIONING (after REST_TIME)
      POSITIONING handled in process_data (wait for MOVE_DONE)
      ACTIVE -> REST on success/fail/timeout
    """
    global trial_state, trial_start_time, trial_counter
    global trial_success, hold_start_time

    now = time.perf_counter()

    if trial_state == "REST":
        # No prints in REST state (per your preference).
        if last_trial_end is None or (now - last_trial_end) >= REST_TIME:
            move_to_random_start()
            trial_counter += 1
            print(f"\n==== NEW TRIAL {trial_counter} ====")

    elif trial_state == "ACTIVE":
        # Success logic
        if abs(motor_pos) <= POSITION_TOLERANCE:
            if not trial_success:
                trial_success = True
                hold_start_time = now
            elif (now - hold_start_time) >= HOLD_TIME_REQUIRED:
                end_trial_sim(success=True)
                return
        else:
            trial_success = False

        # Timeout
        if trial_start_time is not None and (now - trial_start_time) >= MAX_TRIAL_DURATION:
            end_trial_sim(success=False)

# ============================================================
# --- MAIN PROCESS FUNCTION ---
# ============================================================

def process_data(dummy=None):
    global step_count, last_recal_step, trial_state, trial_start_time, _last_printed_state

    # Always ingest Arduino messages at start of each Bonsai tick
    read_arduino_messages()

    # Optional: banner when state changes (not REST)
    if trial_state != _last_printed_state:
        if trial_state != "REST":
            print(f"[STATE] {trial_state}")
        _last_printed_state = trial_state

    # -----------------------------
    # POSITIONING: wait for MOVE_DONE
    # -----------------------------
    if trial_state == "POSITIONING":
        print(f"[POSITIONING] Moving... current={motor_pos} target={target_pos}")

        if motor_done:
            print(f"[POSITIONING] Done. Reached {motor_pos}")
            trial_state = "ACTIVE"
            trial_start_time = time.perf_counter()
            print(f"[STATE] ACTIVE TRIAL {trial_counter} START")

        return [float(np.mean(ema_fr))]

    # -----------------------------
    # REST: only timers/transitions
    # -----------------------------
    if trial_state == "REST":
        update_trial_logic()
        return [float(np.mean(ema_fr))]

    # -----------------------------
    # CALIBRATING or ACTIVE: simulate neural data
    # -----------------------------
    step_count += 1
    fr_raw = simulate_fr()
    ema_fr[:] = fr_raw if step_count == 1 else EMA_ALPHA * fr_raw + (1 - EMA_ALPHA) * ema_fr

    fr_history.append(ema_fr.copy())
    time_history.append(datetime.now().isoformat(timespec="milliseconds"))
    motor_history_sampled.append(motor_pos)

    # -----------------------------
    # CALIBRATION PHASE
    # -----------------------------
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

    # -----------------------------
    # ACTIVE: compute decision
    # -----------------------------
    votes = []
    for ch in range(NUM_CHANNELS):
        if ema_fr[ch] >= thr_hi[ch]:
            votes.append(1)
        elif ema_fr[ch] <= thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    decision = float(np.mean(votes))
    cmd_str = "F" if decision > 0 else "B" if decision < 0 else "0"

    # Verbose ACTIVE print (what you missed)
    print(
        f"[ACTIVE | STEP {step_count:04d}] "
        f"FR={ema_fr.round(2)} | "
        f"CMD={cmd_str} | "
        f"POS={motor_pos} | "
        f"TGT={target_pos}"
    )

    # Send command (only in ACTIVE)
    if arduino is not None:
        if decision > 0:
            arduino.write(b"F")
        elif decision < 0:
            arduino.write(b"B")
        # Neutral: send nothing

        # Safety check based on Arduino-reported position
        if abs(motor_pos) > MAX_TRAVEL:
            print("\n[SAFETY] HARD LIMIT REACHED!")
            print(f"[SAFETY] POS={motor_pos} beyond ±{MAX_TRAVEL}. Sending STOP.")
            try:
                arduino.write(b"S")
            except Exception:
                pass
            finalize()
            raise SystemExit

    # Trial transitions (success/fail/timeout)
    update_trial_logic()
    return [float(np.mean(ema_fr))]

# ============================================================
# --- FINALIZE ---
# ============================================================

def finalize():
    global arduino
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

    if arduino is not None:
        try:
            arduino.write(b"S")
            arduino.close()
        except Exception:
            pass

    print(f"[SAVE] Test run saved to: {fp}")
