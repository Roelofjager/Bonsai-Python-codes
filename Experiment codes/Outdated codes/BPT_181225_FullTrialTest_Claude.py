# BMI control with Arduino position feedback synchronization

import numpy as np
import time
import os
import h5py
from datetime import datetime
import random
import threading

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
MIN_COMMAND_INTERVAL = 0.8  # Increased from 0.5s to 0.8s for 800 microsteps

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

# Motor - synchronized with Arduino feedback
motor_pos_arduino = 0        # Position reported by Arduino
motor_pos_target = 0         # Where we want to be
last_command_time = 0        # Rate limiting
motor_history_sampled = []
motor_history_physical = []

# Thread-safe lock for position updates
position_lock = threading.Lock()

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

arduino = None
serial_reader_thread = None
running = True

def serial_reader():
    """Background thread to read Arduino position updates"""
    global motor_pos_arduino, running
    
    while running and arduino:
        try:
            if arduino.in_waiting > 0:
                line = arduino.readline().decode('ascii').strip()
                
                if line.startswith("POS:"):
                    # Parse position update
                    try:
                        new_pos = int(line.split(":")[1])
                        with position_lock:
                            motor_pos_arduino = new_pos
                            motor_history_physical.append(new_pos)
                    except ValueError:
                        pass
                elif line:
                    # Print other Arduino messages
                    print(f"[ARDUINO] {line}")
                    
        except Exception as e:
            if running:
                print(f"[SERIAL][ERROR] {e}")
            break
    
    print("[SERIAL] Reader thread stopped")

try:
    import serial
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)
    arduino.write(b"R\n" if USE_ENCODER_MODE else b"N\n")
    time.sleep(0.1)
    
    # Request initial position
    arduino.write(b"P\n")
    
    # Start background thread for reading
    serial_reader_thread = threading.Thread(target=serial_reader, daemon=True)
    serial_reader_thread.start()
    
except Exception as e:
    print("[SERIAL] Arduino not connected:", e)
    arduino = None

# ============================================================
# --- STARTUP PRINT BLOCK ---
# ============================================================
print("\n" + "=" * 100)
print("=== BMI HDF5 Test Script with Arduino Position Sync ===")
print("=" * 100)
print(f"[SETTINGS] Number of channels: {NUM_CHANNELS}")
print(f"[SETTINGS] Initial calibration steps: {CALIB_STEPS}")
print(f"[SETTINGS] Travel range: ±{MAX_TRAVEL} steps from center")
print(f"[INIT] Baseline firing rate: {BASELINE_MEAN} ± {BASELINE_NOISE} Hz")

if arduino:
    print(f"[SERIAL] Arduino connected on {PORT} at {BAUD} baud.")
    print(f"[SERIAL] Mode: {'Rotary Encoder' if USE_ENCODER_MODE else 'Neural BMI'}")
else:
    print("[SERIAL] Arduino not connected.")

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

def send_motor_command(direction):
    """Send command to Arduino with rate limiting and safety checks"""
    global motor_pos_target, last_command_time
    
    now = time.perf_counter()
    
    # Rate limiting
    if (now - last_command_time) < MIN_COMMAND_INTERVAL:
        return False
    
    # Calculate new target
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
    
    # Send command
    if arduino:
        try:
            arduino.write(direction.encode("ascii"))
            motor_pos_target = new_target
            last_command_time = now
            return True
        except Exception as e:
            print(f"[SERIAL][WARN] Failed to send command: {e}")
            return False
    
    return False

def get_current_position():
    """Get current position from Arduino (thread-safe)"""
    with position_lock:
        return motor_pos_arduino

def is_motor_at_target():
    """Check if motor has reached target position"""
    return get_current_position() == motor_pos_target

# ============================================================
# --- TRIAL HELPERS ---
# ============================================================

def start_positioning():
    """Initiate movement to random start position"""
    global trial_state, positioning_target, motor_pos_target
    
    trial_state = "POSITIONING"
    
    current_pos = get_current_position()
    
    LEFT_RANGE = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    RIGHT_RANGE = (int(0.25 * MAX_TRAVEL), int(0.75 * MAX_TRAVEL))
    
    positioning_target = random.randint(*(LEFT_RANGE if random.random() < 0.5 else RIGHT_RANGE))
    delta = positioning_target - current_pos
    
    print(f"\n[TRIAL] POSITIONING: Target = {positioning_target}, Current = {current_pos}, Delta = {delta}")
    
    if delta == 0:
        print("[TRIAL] Already at target position")
        trial_state = "ACTIVE"
        return
    
    # Set target (commands will be sent gradually)
    motor_pos_target = positioning_target

def update_positioning():
    """Send commands toward positioning target"""
    current = get_current_position()
    
    if current == positioning_target:
        return True  # Done
    
    # Send next command toward target
    if current < positioning_target:
        send_motor_command("F")
    elif current > positioning_target:
        send_motor_command("B")
    
    return False

def check_positioning():
    """Check if positioning is complete"""
    global trial_state
    
    if update_positioning():
        trial_state = "ACTIVE"
        print(f"[TRIAL] POSITIONING complete at position {get_current_position()}")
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
    current_pos = get_current_position()
    
    if trial_state == "REST":
        if last_trial_end is None or (now - last_trial_end) >= REST_TIME:
            start_positioning()
            trial_start_time = now
            trial_counter += 1
            print(f"\n====NEW TRIAL {trial_counter}====")
    
    elif trial_state == "POSITIONING":
        check_positioning()
    
    elif trial_state == "ACTIVE":
        if abs(current_pos) <= POSITION_TOLERANCE:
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
    
    current_pos = get_current_position()
    
    # During positioning, continue sending commands
    if trial_state == "POSITIONING":
        update_trial_logic()
        motor_history_sampled.append(current_pos)
        return [float(np.mean(ema_fr))]
    
    # REST phase
    if trial_state == "REST":
        update_trial_logic()
        motor_history_sampled.append(current_pos)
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
        motor_history_sampled.append(current_pos)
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
        
        if decision > 0:
            if send_motor_command("F"):
                cmd = "F"
        elif decision < 0:
            if send_motor_command("B"):
                cmd = "B"
    
    # Print status
    sync_status = "✓" if is_motor_at_target() else "⟳"
    print(f"[STEP {step_count}] FR: {ema_fr.round(1)} | Cmd: {cmd} | "
          f"Pos: {current_pos} (target: {motor_pos_target}) {sync_status}")
    
    motor_history_sampled.append(current_pos)
    update_trial_logic()
    
    return [float(np.mean(ema_fr))]

# ============================================================
# --- FINALIZE ---
# ============================================================

def finalize():
    global arduino, running
    print("\n[END SIM] Finalizing and saving data...")
    
    running = False
    
    # Stop motor
    if arduino:
        try:
            arduino.write(b"S")
            time.sleep(0.1)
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
        grp_motor.attrs["note"] = "Positions synchronized with Arduino feedback"
    
    print(f"[SAVE] Data saved to: {fp}")