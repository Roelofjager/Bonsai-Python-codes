import numpy as np
import h5py
import time
import os
import random
from datetime import datetime

# ============================================================
# USER SETTINGS
# ============================================================
NUM_CHANNELS = 2

# Calibration
CALIB_DURATION = 12       # number of process calls before initial calibration
DELTA_SD = 2.0            # SD multiplier for thresholding

# Recalibration
RECALIB_INTERVAL = 20     # recalibrate every 20 process calls
RECALIB_WINDOW = 20       # use last 20 samples

# Firing rate model
BASELINE = 80
BASE_NOISE = 4
BURST_PROB = 0.1
BURST_MAG = (20, 40)
DIP_MAG = (20, 40)

# Motor
MIN_INTERVAL_S = 0.05
MAX_STEPS = 100
PORT = "COM3"
BAUD = 115200

# Save path
BASE_PATH = r"C:\Users\rjager\Documents\MEP\Bonsai\BonsaiPythontest\Tests December 8\Results"
FILE_NAME = "recording_data_TESTMODE.h5"


# ============================================================
# INTERNAL STATE
# ============================================================
step = 0
calibrated = False

fr_history = []
time_history = []
position_history = []

baseline_buffer = [[] for _ in range(NUM_CHANNELS)]

thr_hi = np.full(NUM_CHANNELS, np.nan)
thr_lo = np.full(NUM_CHANNELS, np.nan)

thr_hi_history = []
thr_lo_history = []

step_counter = 0
last_tx = 0

# ============================================================
# OPTIONAL ARDUINO
# ============================================================
try:
    import serial
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)
    arduino.write(b"NeuralBMI\n")
except:
    arduino = None


# ============================================================
# FIRING-RATE GENERATOR
# ============================================================
def generate_fr():
    fr = []
    for _ in range(NUM_CHANNELS):

        base = BASELINE + np.random.randn() * BASE_NOISE
        r = random.random()

        if r < BURST_PROB:
            val = base + random.uniform(*BURST_MAG)
        elif r < 2 * BURST_PROB:
            val = base - random.uniform(*DIP_MAG)
        else:
            val = base

        fr.append(max(0, val))

    return np.array(fr)


# ============================================================
# THRESHOLD CALCULATION
# ============================================================
def compute_thresholds(data):
    data = np.array(data)
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    sd = 1.4826 * mad
    hi = median + DELTA_SD * sd
    lo = median - DELTA_SD * sd
    return hi, lo, median, sd


# ============================================================
# MAIN PROCESS FUNCTION (CALLED BY BONSAI)
# ============================================================
def process_data(dummy=None):
    global step, calibrated, last_tx, step_counter, thr_hi, thr_lo

    step += 1
    fr_vec = generate_fr()

    # store firing rate + time
    fr_history.append(fr_vec)
    time_history.append(datetime.now().isoformat(timespec="milliseconds"))

    # ----------------------------------------------------------
    # INITIAL CALIBRATION
    # ----------------------------------------------------------
    if not calibrated:

        for ch in range(NUM_CHANNELS):
            baseline_buffer[ch].append(fr_vec[ch])

        thr_hi_history.append(thr_hi.copy())
        thr_lo_history.append(thr_lo.copy())

        if step >= CALIB_DURATION:
            print("[CALIB] Performing initial calibration...")

            for ch in range(NUM_CHANNELS):
                hi, lo, median, sd = compute_thresholds(baseline_buffer[ch])
                thr_hi[ch] = hi
                thr_lo[ch] = lo

                print(f"[CALIB] CH{ch+1}: median={median:.2f}, SD={sd:.2f}, hi={hi:.2f}, lo={lo:.2f}")

            calibrated = True
            print("[CALIB] Completed.")

        # motor does not move during calibration
        position_history.append(
            (datetime.now().isoformat(timespec="milliseconds"), step_counter)
        )

        return [float(np.mean(fr_vec))]

    # ----------------------------------------------------------
    # PERIODIC RECALIBRATION
    # ----------------------------------------------------------
    if step % RECALIB_INTERVAL == 0:
        print("[RECALIB] Updating thresholds...")

        for ch in range(NUM_CHANNELS):
            window = [fr[ch] for fr in fr_history[-RECALIB_WINDOW:]]
            hi, lo, median, sd = compute_thresholds(window)
            thr_hi[ch] = hi
            thr_lo[ch] = lo

            print(f"[RECALIB] CH{ch+1}: median={median:.2f}, SD={sd:.2f}, hi={hi:.2f}, lo={lo:.2f}")

    # log thresholds every step
    thr_hi_history.append(thr_hi.copy())
    thr_lo_history.append(thr_lo.copy())

    # ----------------------------------------------------------
    # DECISION
    # ----------------------------------------------------------
    votes = []
    for ch in range(NUM_CHANNELS):
        if fr_vec[ch] >= thr_hi[ch]:
            votes.append(1)
        elif fr_vec[ch] <= thr_lo[ch]:
            votes.append(-1)
        else:
            votes.append(0)

    score = np.mean(votes)
    cmd = "F" if score > 0 else ("B" if score < 0 else None)

    # ----------------------------------------------------------
    # MOTOR COMMAND + CONTINUOUS LOGGING
    # ----------------------------------------------------------
    now = time.perf_counter()
    if cmd and arduino and (now - last_tx >= MIN_INTERVAL_S):
        arduino.write(cmd.encode("ascii"))
        last_tx = now
        step_counter += 1 if cmd == "F" else -1
        step_counter = max(min(step_counter, MAX_STEPS), -MAX_STEPS)

        print(f"[CMD] {cmd} | FR={np.round(fr_vec,2)} | pos={step_counter}")

    # ALWAYS log position (even if no movement)
    position_history.append(
        (datetime.now().isoformat(timespec="milliseconds"), step_counter)
    )

    return [float(np.mean(fr_vec))]


# ============================================================
# SAVE HDF5
# ============================================================
def finalize():
    if not fr_history:
        print("No data collected.")
        return

    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)
    dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(fp, "w") as h5:

        h5.create_dataset("firing_rate", data=np.array(fr_history))
        h5.create_dataset("timestamps", data=np.array([t.encode() for t in time_history], dtype=object), dtype=dt)

        thrgrp = h5.create_group("threshold_history")
        thrgrp.create_dataset("thr_hi", data=np.array(thr_hi_history))
        thrgrp.create_dataset("thr_lo", data=np.array(thr_lo_history))

        # motor
        mgrp = h5.create_group("motor_position")
        times, steps = zip(*position_history)
        mgrp.create_dataset("timestamps", data=np.array([t.encode() for t in times], dtype=object), dtype=dt)
        mgrp.create_dataset("steps", data=np.array(steps))

    print("Saved:", fp)

    if arduino:
        arduino.write(b"S")
        arduino.close()
