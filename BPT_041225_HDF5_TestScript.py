import numpy as np
import time
import os
import h5py
from datetime import datetime
import random

# ============================================================
# --- USER SETTINGS ---
# ============================================================
SAMPLE_RATE = 20000
SAMPLES_PER_BUFFER = 4096
NUM_CHANNELS = 2

# Calibration and control parameters
DELTA_SD = 3.0                 # bigger SD band = less jitter
CALIB_SECONDS = 10.0           # longer calibration period
MIN_INTERVAL_S = 0.05          # Arduino command cooldown

# Rolling average smoothing
EMA_ALPHA = 0.1                # smoothing factor (0.05–0.2 recommended)

USE_ENCODER_MODE = False

BASE_PATH = r"C:\Users\rjager\Documents\MEP\Bonsai\BonsaiPythontest\Tests December 8\Results"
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

_fr_history = []            # smoothed firing rates
_time_history = []
_position_history = []
_robust_sd_history = []     # store SD per calibration event

_ema_fr = np.zeros(NUM_CHANNELS)  # rolling average array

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
# --- NEURAL ACTIVITY SIMULATION ---
# ============================================================
def simulate_firing_rates():
    """
    Produces realistically noisy firing rates:
        - baseline around 5 Hz
        - high bursts
        - low dips
    """

    fr = []
    p_high = 0.1
    p_low = 0.1

    for _ in range(NUM_CHANNELS):

        baseline = 5 + np.random.randn() * 0.5
        r = random.random()

        if r < p_high:
            value = baseline + 5 + np.random.randn() * 1.5
        elif r < (p_high + p_low):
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
    global _calibrated, _thr_hi, _thr_lo, _last_cmd
    global _last_tx, _step_counter, _ema_fr

    current_time = time.perf_counter()
    elapsed = current_time - start_time

    # --- Simulate raw firing ---
    fr_vec = simulate_firing_rates()

    # --- Update exponential moving average ---
    if len(_fr_history) == 0:
        _ema_fr = fr_vec.copy()
    else:
        _ema_fr = EMA_ALPHA * fr_vec + (1 - EMA_ALPHA) * _ema_fr

    # --- Log smoothed rate ---
    _fr_history.append(_ema_fr.copy())

    # --- Timestamp ---
    _time_history.append(datetime.now().isoformat(timespec="milliseconds"))


    # =========================================================
    # --- 1. CALIBRATION ---
    # =========================================================
    if not _calibrated:
        for ch in range(NUM_CHANNELS):
            _baseline_rates[ch].append(_ema_fr[ch])

        if elapsed >= CALIB_SECONDS:
            print("\n[CALIB] Calibration finished. Computing thresholds...")

            for ch in range(NUM_CHANNELS):
                rates = np.array(_baseline_rates[ch])
                med = np.median(rates)
                mad = np.median(np.abs(rates - med))
                robust_sd = 1.4826 * mad

                _thr_hi[ch] = med + DELTA_SD * robust_sd
                _thr_lo[ch] = med - DELTA_SD * robust_sd

                _robust_sd_history.append(robust_sd)

                print(f"[CALIB] CH{ch+1}: median={med:.2f}, SD={robust_sd:.2f}, hi={_thr_hi[ch]:.2f}, lo={_thr_lo[ch]:.2f}")

            print("[CALIB] Completed.\n")
            _calibrated = True

        return [float(np.mean(_ema_fr))]


    # =========================================================
    # --- 2. ACTIVE CONTROL ---
    # =========================================================
    votes = []
    for ch in range(NUM_CHANNELS):
        rate = _ema_fr[ch]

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

                _step_counter += 1 if cmd == "F" else -1

                _position_history.append(
                    (datetime.now().isoformat(timespec="milliseconds"), _step_counter)
                )

                if abs(_step_counter) >= MAX_STEPS:
                    print("[SAFETY] Limit reached. Sending stop.")
                    arduino.write(b"S")
                    _step_counter = max(min(_step_counter, MAX_STEPS), -MAX_STEPS)

                print(f"[CMD] {cmd} | FR={np.round(_ema_fr, 2)} | pos={_step_counter}")

            except Exception as e:
                print("[SERIAL][WARN]", e)

        _last_cmd = cmd


    # =========================================================
    # --- 4. RESET LOGIC ---
    # =========================================================
    neutral = True
    for ch in range(NUM_CHANNELS):
        if _ema_fr[ch] >= _thr_hi[ch] or _ema_fr[ch] <= _thr_lo[ch]:
            neutral = False
            break

    if neutral:
        _last_cmd = None

    return [float(np.mean(_ema_fr))]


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

    dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(fp, "w") as h5:

        h5.create_dataset("firing_rate", data=np.array(_fr_history))

        time_bytes = np.array([t.encode("utf-8") for t in _time_history], dtype=object)
        h5.create_dataset("timestamps", data=time_bytes, dtype=dt)

        if _position_history:
            grp = h5.create_group("motor_position")
            times, steps = zip(*_position_history)

            time_bytes2 = np.array([t.encode("utf-8") for t in times], dtype=object)
            grp.create_dataset("timestamps", data=time_bytes2, dtype=dt)
            grp.create_dataset("steps", data=np.array(steps))

        calib = h5.create_group("calibration")
        calib.create_dataset("thr_hi", data=_thr_hi)
        calib.create_dataset("thr_lo", data=_thr_lo)
        calib.create_dataset("robust_sd_history", data=np.array(_robust_sd_history))

    if arduino:
        try:
            arduino.write(b"S")
            arduino.close()
        except:
            pass

    print("=== Test run saved successfully. ===")
