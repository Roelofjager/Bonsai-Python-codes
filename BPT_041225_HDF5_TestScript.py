import numpy as np
import time
import os
import h5py
from datetime import datetime
import random

# ============================================================
# --- USER SETTINGS ---
# ============================================================
SAMPLE_RATE = 20000                 # not used directly (for compatibility)
SAMPLES_PER_BUFFER = 4096           # "
NUM_CHANNELS = 2                    # simulate 2 neural channels

DELTA_SD = 2.0
CALIB_SECONDS = 5.0                 # calibration period
MIN_INTERVAL_S = 0.05               # cooldown between commands

USE_ENCODER_MODE = False

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\TestRuns"
RECORDING_SPEC = "TESTMODE"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

PORT = "COM3"
BAUD = 115200

# ============================================================
# --- INTERNAL STATE ---
# ============================================================
_baseline_rates = [[] for _ in range(NUM_CHANNELS)]
_thr_hi = np.zeros(NUM_CHANNELS)
_thr_lo = np.zeros(NUM_CHANNELS)
_calibrated = False

_fr_history = []
_time_history = []
_position_history = []
_running_std_history = []

_last_tx = 0
_last_cmd = None

_step_counter = 0
MAX_STEPS = 100

# ============================================================
# --- CONNECT TO ARDUINO ---
# ============================================================
try:
    import serial
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)

    if USE_ENCODER_MODE:
        arduino.write(b"RotaryEncoder\n")
        print("[SERIAL] Test script in encoder mode.")
    else:
        arduino.write(b"NeuralBMI\n")
        print("[SERIAL] Test script in BMI test mode.")

except Exception as e:
    print("[SERIAL][ERR] could not open port:", e)
    arduino = None

print("=== Test mode started ===")
print("Simulating artificial brain activity...\n")

# ============================================================
# --- SIMULATE REALISTIC, SYMMETRIC NEURAL ACTIVITY ---
# ============================================================
def simulate_firing_rates():
    """
    Produces firing rates for each channel with:
      - baseline activity (~5 Hz)
      - high bursts (≈ +5 Hz)
      - low dips (≈ –3 Hz)
    Each with equal probability.
    """

    fr = []
    p_high = 0.1     # 10% chance of a high burst
    p_low  = 0.1     # 10% chance of an inhibitory dip

    for _ in range(NUM_CHANNELS):

        baseline = 5 + np.random.randn() * 0.5

        r = random.random()

        if r < p_high:
            value = baseline + 5 + np.random.randn() * 1.5

        elif r < p_high + p_low:
            value = max(0, baseline - 3 + np.random.randn() * 0.5)

        else:
            value = baseline

        fr.append(float(value))

    return np.array(fr)


# ============================================================
# --- MAIN PROCESSOR (CALLED BY BONSAI) ---
# ============================================================
start_time = time.perf_counter()

def process_data(dummy=None):
    """
    Bonsai calls this periodically via Timer → Exec.
    We ignore the argument and simulate firing rates.
    """
    global _calibrated, _thr_hi, _thr_lo, _last_cmd
    global _last_tx, _step_counter

    current_time = time.perf_counter()
    elapsed = current_time - start_time

    # Generate artificial firing rates
    fr_vec = simulate_firing_rates()

    # Log rates & timestamps
    _fr_history.append(fr_vec)
    _time_history.append(datetime.now().isoformat(timespec="milliseconds"))

    # =========================================================
    # --- 1. CALIBRATION PHASE ---
    # =========================================================
    if not _calibrated:
        for ch in range(NUM_CHANNELS):
            _baseline_rates[ch].append(fr_vec[ch])

        if elapsed >= CALIB_SECONDS:
            print("\n[CALIB] Calibration finished. Computing thresholds...")

            for ch in range(NUM_CHANNELS):
                rates = np.array(_baseline_rates[ch])
                med = np.median(rates)
                mad = np.median(np.abs(rates - med))
                robust_sd = 1.4826 * mad

                _thr_hi[ch] = med + DELTA_SD * robust_sd
                _thr_lo[ch] = med - DELTA_SD * robust_sd

                print(f"[CALIB] CH{ch+1}: median={med:.2f}, SD={robust_sd:.2f}, "
                      f"hi={_thr_hi[ch]:.2f}, lo={_thr_lo[ch]:.2f}")

            print("[CALIB] Completed.\n")
            _calibrated = True

        return [float(np.mean(fr_vec))]

    # =========================================================
    # --- 2. ACTIVE PHASE ---
    # =========================================================
    votes = []
    for ch in range(NUM_CHANNELS):
        rate = fr_vec[ch]

        if rate >= _thr_hi[ch]:
            votes.append(1)
        elif rate <= _thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    decision = np.mean(votes)

    cmd = None
    if decision > 0:
        cmd = "F"
    elif decision < 0:
        cmd = "B"

    # =========================================================
    # --- 3. SEND MOTOR COMMAND ---
    # =========================================================
    if cmd and arduino is not None:

        now = time.perf_counter()

        if now - _last_tx >= MIN_INTERVAL_S:
            try:
                arduino.write(cmd.encode("ascii"))
                _last_tx = now

                # Update virtual position
                _step_counter += 1 if cmd == "F" else -1

                _position_history.append(
                    (datetime.now().isoformat(timespec="milliseconds"), _step_counter)
                )

                # Safety limit
                if abs(_step_counter) >= MAX_STEPS:
                    print("[SAFETY] Limit reached. Sending stop.")
                    arduino.write(b"S")
                    _step_counter = max(min(_step_counter, MAX_STEPS), -MAX_STEPS)

                print(f"[CMD] {cmd} | FR={np.round(fr_vec,2)} | pos={_step_counter}")

            except Exception as e:
                print("[SERIAL][WARN]", e)

        _last_cmd = cmd

    # =========================================================
    # --- 4. RESET LOGIC ---
    # =========================================================
    neutral = True
    for ch in range(NUM_CHANNELS):
        if fr_vec[ch] >= _thr_hi[ch] or fr_vec[ch] <= _thr_lo[ch]:
            neutral = False
            break

    if neutral:
        _last_cmd = None

    return [float(np.mean(fr_vec))]


# ============================================================
# --- FINALIZE ---
# ============================================================
def finalize():
    if not _fr_history:
        print("No data to save.")
        return

    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    print(f"\nSaving test data to {fp}")

    # Proper UTF-8 string dtype
    dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(fp, "w") as h5:

        # Firing rates
        h5.create_dataset("firing_rate", data=np.array(_fr_history))

        # Timestamps
        h5.create_dataset("timestamps", data=np.array(_time_history), dtype=dt)

        # Motor tracking
        if _position_history:
            grp = h5.create_group("motor_position")
            times, steps = zip(*_position_history)
            grp.create_dataset("timestamps", data=np.array(times), dtype=dt)
            grp.create_dataset("steps", data=np.array(steps))

        # Calibration parameters
        calib = h5.create_group("calibration")
        calib.create_dataset("thr_hi", data=_thr_hi)
        calib.create_dataset("thr_lo", data=_thr_lo)

    # Close Arduino safely
    if arduino:
        try:
            arduino.write(b"S")
            arduino.close()
        except:
            pass

    print("=== Test run saved successfully. ===")
