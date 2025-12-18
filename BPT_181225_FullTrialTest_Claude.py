# Py file for the trial run on simulated firing rates and motor position logging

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
USE_ENCODER_MODE = False
MIN_INTERVAL_S = 0.05
MOTOR_STEP_TIME = 0.2  # Time per physical step (seconds)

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

# Motor - NEW: Separate target and actual position
motor_pos_target = 0      # Where we want to be
motor_pos_actual = 0      # Where we physically are
motor_command_queue = []  # Pending commands
motor_last_step_time = 0  # When last physical step completed
motor_history_sampled = []
motor_history_physical = []
last_tx = 0

# ============================================================
# --- TRIAL STATE ---
# ============================================================

trial_state = "CALIBRATING"
positioning_target = None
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
print("=" * 100)
print("=== BMI HDF5 Test Script ===")
print("=" * 100)
print("Test mode started.")
print("Simulating neural activity...\n")
print(f"[SETTINGS] Number of channels: {NUM_CHANNELS}")
print(f"[SETTINGS] Initial calibration steps: {CALIB_STEPS}")
print(f"[SETTINGS] Recalibration every {RECAL_INTERVAL} steps")
print(f"[SETTINGS] Recalibration window length: {RECAL_WINDOW} steps")
print(f"[SETTINGS] Detection threshold: median ± {DELTA_SD} × MAD")
print(f"[SETTINGS] Travel range: ±{MAX_TRAVEL} steps from center")
print(f"[SETTINGS] Motor step time: {MOTOR_STEP_TIME}s per step")
print(f"[INIT] Baseline firing rate: {BASELINE_MEAN} ± {BASELINE_NOISE} Hz")
print(f"[INIT] Motor starting position: {motor_pos_actual}")
if arduino:
    print(f"[SERIAL] Arduino connected on {PORT} at {BAUD} baud.")
else:
    print("[SERIAL] Arduino not connected.")
if USE_ENCODER_MODE:
    print("[SERIAL] Using Rotary Encoder mode.")
else:
    print("[SERIAL] Using Neural BMI mode.")
print("=" * 100 + "\n")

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
# --- MOTOR CONTROL ---
# ============================================================

def update_motor_position():
    """Process one step from the command queue if enough time has passed"""
    global motor_pos_actual, motor_last_step_time, motor_command_queue
    
    now = time.perf_counter()
    
    # Check if we can execute a step
    if (motor_command_queue and 
        (now - motor_last_step_time) >= MOTOR_STEP_TIME):
        
        cmd = motor_command_queue.pop(0)
        
        # Send to Arduino
        if arduino:
            try:
                arduino.write(cmd.encode("ascii"))
            except Exception as e:
                print(f"[SERIAL][WARN] Failed to send command: {e}")
        
        # Update actual position
        if cmd == "F":
            motor_pos_actual += 1
        elif cmd == "B":
            motor_pos_actual -= 1
        
        motor_last_step_time = now
        motor_history_physical.append(motor_pos_actual)
        
        return True
    
    return False

def queue_motor_command(direction):
    """Add a command to the queue if within bounds"""
    global motor_pos_target, motor_command_queue
    
    if direction == "F":
        new_target = motor_pos_target + 1
    elif direction == "B":
        new_target = motor_pos_target - 1
    else:
        return False
    
    # Safety check
    if abs(new_target) > MAX_TRAVEL:
        print(f"\n[SAFETY] Command rejected: would exceed ±{MAX_TRAVEL} limit")
        return False
    
    motor_pos_target = new_target
    motor_command_queue.append(direction)
    return True

def is_motor_ready():
    """Check if motor has reached its target position"""
    return motor_pos_actual == motor_pos_target and len(motor_command_queue) == 0

# ============================================================
# --- TRIAL HELPERS ---
# ============================================================

def start_positioning():
    """Initiate movement to random start position"""
    global trial_state, positioning_target, motor_pos_target
    
    trial_state = "POSITIONING"
    
    LEFT_RANGE = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    RIGHT_RANGE = (int(0.25 * MAX_TRAVEL), int(0.75 * MAX_TRAVEL))
    
    positioning_target = random.randint(*(LEFT_RANGE if random.random() < 0.5 else RIGHT_RANGE))
    delta = positioning_target - motor_pos_actual
    
    print(f"\n[TRIAL] POSITIONING: Moving from {motor_pos_actual} to {positioning_target} ({abs(delta)} steps)")
    
    if delta == 0:
        print("[TRIAL] Already at target position")
        trial_state = "ACTIVE"
        return
    
    # Queue all movement commands
    cmd = "F" if delta > 0 else "B"
    for _ in range(abs(delta)):
        queue_motor_command(cmd)

def check_positioning():
    """Check if positioning is complete"""
    global trial_state
    
    if is_motor_ready():
        trial_state = "ACTIVE"
        print(f"[TRIAL] POSITIONING complete. Motor at position {motor_pos_actual}")
        return True
    return False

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
            start_positioning()
            trial_start_time = now
            trial_counter += 1
            print(f"\n====NEW TRIAL {trial_counter}====")
    
    elif trial_state == "POSITIONING":
        check_positioning()
    
    elif trial_state == "ACTIVE":
        # Use actual position for trial logic
        if abs(motor_pos_actual) <= POSITION_TOLERANCE:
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
    global step_count, calibrated, last_recal_step, ema_fr, trial_state
    
    # Always update motor position first
    update_motor_position()
    
    # During positioning, still process neural data but don't make decisions
    if trial_state == "POSITIONING":
        update_trial_logic()
        motor_history_sampled.append(motor_pos_actual)
        return [float(np.mean(ema_fr))]
    
    # REST phase
    if trial_state == "REST":
        update_trial_logic()
        motor_history_sampled.append(motor_pos_actual)
        return [float(np.mean(ema_fr))]
    
    # Process neural data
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
            print("[CALIB] Completed. Entering REST phase.")
        
        thr_hi_history.append(thr_hi.copy())
        thr_lo_history.append(thr_lo.copy())
        motor_history_sampled.append(motor_pos_actual)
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
    # DECISION (only during ACTIVE trial)
    # --------------------------------------------------------
    cmd = None
    if trial_state == "ACTIVE":
        votes = []
        for ch in range(NUM_CHANNELS):
            if ema_fr[ch] >= thr_hi[ch]:
                votes.append(1)
            elif ema_fr[ch] <= thr_lo[ch]:
                votes.append(-1)
            else:
                votes.append(0)
        
        decision = np.mean(votes)
        
        now = time.perf_counter()
        if decision > 0 and (now - last_tx) >= MIN_INTERVAL_S:
            if queue_motor_command("F"):
                cmd = "F"
        elif decision < 0 and (now - last_tx) >= MIN_INTERVAL_S:
            if queue_motor_command("B"):
                cmd = "B"
    
    # Print status
    queue_len = len(motor_command_queue)
    print(f"[STEP {step_count}] FR: {ema_fr.round(1)} | Cmd: {cmd} | "
          f"Pos: {motor_pos_actual} (target: {motor_pos_target}, queue: {queue_len})")
    
    motor_history_sampled.append(motor_pos_actual)
    update_trial_logic()
    
    return [float(np.mean(ema_fr))]

# ============================================================
# --- FINALIZE ---
# ============================================================

def finalize():
    global arduino
    print("\n[END SIM] Finalizing and saving data...")
    
    # Stop motor
    if arduino:
        try:
            arduino.write(b"S")
            arduino.close()
        except:
            pass
    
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
        
        # Save metadata
        grp_motor.attrs["note"] = "sampled_position: logged every process_data call; physical_position: logged at each physical step"
    
    print(f"[SAVE] Data saved to: {fp}")
