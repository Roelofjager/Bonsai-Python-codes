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
SAMPLE_RATE = 20000
SAMPLES_PER_BUFFER = 4096
NUM_CHANNELS = 2               # simulate 2 channels
DELTA_SD = 2.0
CALIB_SECONDS = 5.0
MIN_INTERVAL_S = 0.05
USE_ENCODER_MODE = False
BASE_PATH = r"C:\Users\rjager\Documents\MEP\Bonsai\BonsaiPythontest\Tests november 25\Results"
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
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)

    if USE_ENCODER_MODE:
        arduino.write(b"RotaryEncoder\n")
        print("[SERIAL] Test script in encoder mode.")
    else:
        arduino.write(b"NeuralBMI\n")
        print("[SERIAL] Test script in BMI test mode.")

except Exception as e:
    print("[SERIAL][ERR]", e)
    arduino = None

print("=== Test mode started ===")
print("Simulating artificial brain activity...")

# ============================================================
# --- SIMULATE RANDOM BRAIN ACTIVITY ---
# ============================================================
def simulate_firing_rates():
    """
    Produces firing rates per channel.
    Rare random bursts to test threshold crossing.
    """
    fr = []

    for _ in range(NUM_CHANNELS):
        baseline = 5 + np.random.randn()*0.5

        if random.random() < 0.1:
            burst = baseline + 5 + np.random.randn()*1.5
            fr.append(burst)
        else:
            fr.append(baseline)

    return np.array(fr)


# ============================================================
# --- MAIN PROCESSOR (CALLED BY BONSAI) ---
# ============================================================
start_time = time.perf_counter()

def process_data(dummy=None):
    """
    Bonsai will call this periodically using a Timer.
    Instead of neural data, we simulate firing rates and run
    the same BMI logic as the real script.
    """
    global _calibrated, _thr_hi, _thr_lo, _last_cmd
    global _last_tx, _step_counter

    current_time = time.perf_counter()
    elapsed = current_time - start_time

    fr_vec = simulate_firing_rates()

    # --- store for file output ---
    _fr_history.append(fr_vec)
    _time_history.append(datetime.now().isoformat(timespec="milliseconds"))

    # =========================================================
    # --- 1. CALIBRATION PHASE ---
    # =========================================================
    if not _calibrated:
        for ch in range(NUM_CHANNELS):
            _baseline_rates[ch].append(fr_vec[ch])

        if elapsed >= CALIB_SECONDS:
            for ch in range(NUM_CHANNELS):
                rates = np.array(_baseline_rates[ch])
                med = np.median(rates)
                mad = np.median(np.abs(rates - med))
                robust_sd = 1.4826 * mad

                _thr_hi[ch] = med + DELTA_SD * robust_sd
                _thr_lo[ch] = med - DELTA_SD * robust_sd

                print(f"[CALIB] CH{ch+1}: median={med:.2f}, SD={robust_sd:.2f}, hi={_thr_hi[ch]:.2f}, lo={_thr_lo[ch]:.2f}")

            _calibrated = True
            print("[CALIB] Completed.\n")

        return [float(np.mean(fr_vec))]

    # =========================================================
    # --- 2. ACTIVE PHASE ---
    # =========================================================
    # Per-channel decisions
    votes = []
    for ch in range(NUM_CHANNELS):
        if fr_vec[ch] >= _thr_hi[ch]:
            votes.append(1)
        elif fr_vec[ch] <= _thr_lo[ch]:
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
                arduino.write(cmd.encode('ascii'))
                _last_tx = now

                # update virtual position
                _step_counter += 1 if cmd == "F" else -1
                _position_history.append((datetime.now().isoformat(timespec="milliseconds"), _step_counter))

                if abs(_step_counter) >= MAX_STEPS:
                    print("[SAFETY] Limit reached. Sending stop.")
                    arduino.write(b"S")
                    _step_counter = max(min(_step_counter, MAX_STEPS), -MAX_STEPS)

                print(f"[CMD] {cmd} | FR={fr_vec} | pos={_step_counter}")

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

    print(f"Saving test data to {fp}")

    with h5py.File(fp, "w") as h5:
        h5.create_dataset("firing_rate", data=np.array(_fr_history))
        h5.create_dataset("timestamps", data=np.string_(np.array(_time_history)))

        if _position_history:
            grp = h5.create_group("motor_position")
            times, steps = zip(*_position_history)
            grp.create_dataset("timestamps", data=np.string_(np.array(times)))
            grp.create_dataset("steps", data=np.array(steps))

        calib = h5.create_group("calibration")
        calib.create_dataset("thr_hi", data=_thr_hi)
        calib.create_dataset("thr_lo", data=_thr_lo)

    if arduino:
        try:
            arduino.write(b"S")
            arduino.close()
        except:
            pass

    print("=== Test run saved successfully. ===")
