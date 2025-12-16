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
MAX_TRAVEL = 30               # for simulated motor position

# Calibration and recalibration settings
CALIB_STEPS = 30              # number of process_data calls for initial calibration
RECAL_WINDOW = 50             # how many past steps to use for recalibration
RECAL_INTERVAL = 20           # how many steps between recalibrations
DELTA_SD = 1.5                # threshold multiplier

# Neural activity model
BASELINE_MEAN = 80
BASELINE_NOISE = 8
EMA_ALPHA = 0.25
EVENT_PROB = 0.10
BURST_MAG = (15, 45)
DIP_MAG = (15, 45)

# Arduino settings
PORT = "COM3"
BAUD = 115200
USE_ENCODER_MODE = False
MIN_INTERVAL_S = 0.05

# Saving
BASE_PATH = r"C:\Users\rjager\Documents\MEP\Bonsai\BonsaiPythontest\Tests December 8\Results"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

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

# MOTOR STATE
motor_pos = 0
motor_history = []
last_tx = 0

# ============================================================
# --- ARDUINO INITIALIZATION ---
# ============================================================

try:
    import serial
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)

    if USE_ENCODER_MODE:
        arduino.write(b"RotaryEncoder\n")
    else:
        arduino.write(b"NeuralBMI\n")
        
except Exception as e:
    print("[SERIAL] Could not open port:", e)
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
# --- FIRING RATE SIMULATOR ---
# ============================================================

def simulate_fr():
    fr = []
    for _ in range(NUM_CHANNELS):

        base = BASELINE_MEAN + np.random.randn() * BASELINE_NOISE
        r = random.random()

        if r < EVENT_PROB:  # burst
            value = base + np.random.uniform(*BURST_MAG)
        elif r < 2 * EVENT_PROB:  # dip
            value = base - np.random.uniform(*DIP_MAG)
        else:
            value = base

        fr.append(max(0, value))

    return np.array(fr)


# ============================================================
# --- MAIN PROCESS FUNCTION (called by Bonsai) ---
# ============================================================

def process_data(dummy=None):
    global step_count, calibrated, thr_hi, thr_lo, ema_fr
    global motor_pos, motor_history, last_tx
    global last_recal_step, arduino

    step_count += 1

    # Simulate neural data
    fr_raw = simulate_fr()

    # Exponential smoothing
    if step_count == 1:
        ema_fr = fr_raw.copy()
    else:
        ema_fr = EMA_ALPHA * fr_raw + (1 - EMA_ALPHA) * ema_fr

    fr_history.append(ema_fr.copy())
    time_history.append(datetime.now().isoformat(timespec="milliseconds"))

    # --------------------------------------------------------
    # INITIAL CALIBRATION
    # --------------------------------------------------------
    if not calibrated:
        for ch in range(NUM_CHANNELS):
            baseline_store[ch].append(ema_fr[ch])
        
        # ALWAYS log motor here:
        motor_history.append(motor_pos)

        if step_count == CALIB_STEPS:
            print("[CALIB] Initial calibration completed.")

            for ch in range(NUM_CHANNELS):
                arr = np.array(baseline_store[ch])
                med = np.median(arr)
                mad = np.median(np.abs(arr - med))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd

            calibrated = True
            last_recal_step = step_count

        thr_hi_history.append(thr_hi.copy())
        thr_lo_history.append(thr_lo.copy())
        return [float(np.mean(ema_fr))]

    # --------------------------------------------------------
    # BUILD ROLLING BUFFER
    # --------------------------------------------------------
    for ch in range(NUM_CHANNELS):
        rolling_buffer[ch].append(ema_fr[ch])
        if len(rolling_buffer[ch]) > RECAL_WINDOW:
            rolling_buffer[ch].pop(0)

    # --------------------------------------------------------
    # PERIODIC RECALIBRATION
    # --------------------------------------------------------
    if step_count - last_recal_step >= RECAL_INTERVAL:
        last_recal_step = step_count
        print(f"[RECAL] Recalibration at step {step_count}")

        for ch in range(NUM_CHANNELS):
            buf = np.array(rolling_buffer[ch])
            if len(buf) > 2:
                med = np.median(buf)
                mad = np.median(np.abs(buf - med))
                sd = 1.4826 * mad
                thr_hi[ch] = med + DELTA_SD * sd
                thr_lo[ch] = med - DELTA_SD * sd

    thr_hi_history.append(thr_hi.copy())
    thr_lo_history.append(thr_lo.copy())

    # --------------------------------------------------------
    # DECISION LOGIC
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
    # MOTOR COMMAND + LOGGING
    # --------------------------------------------------------
    if cmd is not None:

        # Update simulated motor position
        previous_pos = motor_pos
        motor_pos += (1 if cmd == "F" else -1)

        # Safety clamp check
        if motor_pos > MAX_TRAVEL or motor_pos < -MAX_TRAVEL:
            print("\n[SAFETY] HARD LIMIT REACHED!")
            print(f"[SAFETY] Motor attempted to move to {motor_pos}, beyond ±{MAX_TRAVEL}.")
            motor_pos = max(min(motor_pos, MAX_TRAVEL), -MAX_TRAVEL)
            motor_history.append(motor_pos)

            if arduino:
                try:
                    arduino.write(b"S")
                except:
                    pass

            print("[SAFETY] Finalizing and shutting down...\n")
            finalize()
            raise SystemExit

        # Try sending command to Arduino
        now = time.perf_counter()
        if arduino is not None and (now - last_tx) >= MIN_INTERVAL_S:
            try:
                arduino.write(cmd.encode("ascii"))
                last_tx = now
            except Exception as e:
                print("[SERIAL][WARN] Arduino write failed:", e)
    
    # Print motor position
    print(f"[STEP {step_count}] | Firing rate: {ema_fr.round(2)} | Command: {cmd} | Motor movement: {previous_pos} -> {motor_pos}")

    # ALWAYS log motor position every step (this was missing!)
    motor_history.append(motor_pos)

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
        h5.create_dataset("motor_position", data=np.array(motor_history))

        dt = h5py.string_dtype(encoding="utf-8")
        t_bytes = np.array([t.encode() for t in time_history], dtype=object)
        h5.create_dataset("timestamps", data=t_bytes, dtype=dt)
    
    print(f"[SAVE] Saving test run to:\n{fp}")

    if arduino:
        try:
            arduino.write(b"S")
            arduino.close()
        except:
            pass

    print("\n=== Test run saved successfully ===")
    print(fp)
