# ============================================================
# Rotary Encoder Trial Script (DISCRETE ENCODER COMPATIBLE)
# ============================================================

import time
import os
import h5py
from datetime import datetime
import numpy as np
import random
import serial

# =========================
# USER SETTINGS
# =========================

PORT = "COM3"
BAUD = 115200

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "ROTARY_ENCODER_TRIALS"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

MAX_TRIAL_DURATION = 45.0
HOLD_TIME_REQUIRED = 1.0
REST_TIME = 10.0
POSITION_TOLERANCE = 2
MAX_TRAVEL = 30
MIN_STEP_INTERVAL_S = 0.02

# =========================
# INTERNAL STATE
# =========================

serial_alive = False
arduino = None

motor_pos = 0
last_motor_pos = None
awaiting_step = False
last_cmd_time = 0.0

# Logs
position_log = []
step_log = []
mode_log = []
dir_switch_log = []   

trial_log = []

trial_state = "REST"
trial_counter = 0
trial_start_time = None
hold_start_time = None
last_trial_end = None
trial_success = False

start_target = 0
active_target = 0

header_printed = False

encoder_enabled = False
# =========================
# SERIAL HELPERS
# =========================

def safe_write(payload: bytes) -> bool:
    global serial_alive
    if not serial_alive or arduino is None:
        return False
    try:
        arduino.write(payload)
        return True
    except Exception:
        serial_alive = False
        try:
            encoder_disable()
        except Exception:
            pass
        return False

def set_mode_encoder():
    safe_write(b"R\n")

def set_mode_bmi():
    safe_write(b"N\n")

def encoder_enable():
    global encoder_enabled
    if not encoder_enabled:
        safe_write(b"E1")
        encoder_enabled = True
        print("[ENCODER] ENABLED")

def encoder_disable():
    global encoder_enabled
    if encoder_enabled:
        safe_write(b"E0")
        encoder_enabled = False
        print("[ENCODER] DISABLED")



def read_arduino_messages():
    global motor_pos, last_motor_pos, awaiting_step, serial_alive

    if not serial_alive or arduino is None:
        return

    try:
        while arduino.in_waiting > 0:
            line = arduino.readline().decode(errors="ignore").strip()
            ts = datetime.now().isoformat(timespec="milliseconds")

            if line.startswith("MODE:"):
                mode_log.append((ts, line.split(":", 1)[1]))

            elif line.startswith("DIR_SWITCH:"):
                direction = int(line.split(":")[1])
                dir_switch_log.append((ts, direction))

            elif line.startswith("POS:"):
                pos_val = int(line.split(":")[1])
                last_motor_pos = motor_pos
                motor_pos = pos_val
                position_log.append((ts, motor_pos))
                if last_motor_pos != motor_pos:
                    awaiting_step = False

            elif line.startswith("STEP:"):
                parts = line.split()
                direction = int(parts[0].split(":")[1])
                pos_val = None
                src = None

                for p in parts:
                    if p.startswith("POS:"):
                        pos_val = int(p.split(":")[1])
                    if p.startswith("SRC:"):
                        src = p.split(":")[1]

                motor_pos = pos_val
                position_log.append((ts, motor_pos))
                step_log.append((ts, direction, pos_val, src))
                awaiting_step = False

            elif line.startswith("LIMIT:"):
                symbol = line.split(":", 1)[1]
                direction = +1 if symbol == "+" else -1
                dir_switch_log.append((ts, direction))
                print(f"[LIMIT] Hit travel limit ({symbol})")

    except Exception:
        serial_alive = False

# =========================
# TRIAL HELPERS
# =========================

def choose_random_start_target():
    left = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    right = (int(0.25 * MAX_TRAVEL), int(0.75 * MAX_TRAVEL))
    return random.randint(*(left if random.random() < 0.5 else right))

def clamp_target():
    return int(max(-MAX_TRAVEL, min(MAX_TRAVEL, active_target)))

def begin_positioning():
    global trial_state, start_target
    trial_state = "POSITIONING"
    start_target = choose_random_start_target()
    set_mode_bmi()
    encoder_disable()
    print(f"\n=== NEW TRIAL {trial_counter} ===")
    print("[STATE] POSITIONING")
    print(f"[POSITIONING] Target = {start_target}")

def begin_active_trial():
    global trial_state, trial_start_time
    trial_state = "ACTIVE"
    trial_start_time = time.perf_counter()
    set_mode_encoder()
    encoder_enable()
    print("[STATE] ACTIVE")
    print("[ACTIVE] Mouse controls encoder")

def end_trial(success: bool):
    global trial_state, last_trial_end
    trial_state = "REST"
    encoder_disable()
    last_trial_end = time.perf_counter()

    encoder_disable()
    print("[STATE] REST")
    print(f"[TRIAL {trial_counter}] {'SUCCESS' if success else 'FAILURE'}")

def step_one_toward_start_target():
    global awaiting_step, last_cmd_time

    # Hard travel limits
    if motor_pos <= -MAX_TRAVEL:
        return "-"
    if motor_pos >= MAX_TRAVEL:
        return "-"
    
    delta = start_target - motor_pos

    if delta == 0 or awaiting_step:
        return "-"
    now = time.perf_counter()
    if (now - last_cmd_time) < MIN_STEP_INTERVAL_S:
        return "."
    cmd = b"F" if delta > 0 else b"B"
    if safe_write(cmd):
        awaiting_step = True
        last_cmd_time = now
        return cmd.decode()
    return "X"

def update_trial_logic():
    global trial_counter, trial_success, hold_start_time

    now = time.perf_counter()

    if trial_state == "REST":
        encoder_disable()
        if last_trial_end is None or (now - last_trial_end) >= REST_TIME:
            trial_counter += 1
            begin_positioning()
        return

    if trial_state == "POSITIONING":
        step_one_toward_start_target()
        if motor_pos == start_target:
            begin_active_trial()
        return

    if trial_state == "ACTIVE":
        if abs(motor_pos - active_target) <= POSITION_TOLERANCE:
            if not trial_success:
                trial_success = True
                hold_start_time = now
            elif (now - hold_start_time) >= HOLD_TIME_REQUIRED:
                end_trial(True)
        else:
            trial_success = False
            hold_start_time = None

        if (now - trial_start_time) >= MAX_TRIAL_DURATION:
            end_trial(False)

def print_status_line(cmd_sent="-"):
    if trial_state == "POSITIONING":
        tgt = start_target
    else:
        tgt = active_target

    delta = int(tgt - motor_pos)

    state_str = f"[{trial_state:<10}]"
    trial_str = f"TRIAL = {trial_counter:3d}"
    pos_str = f"POS = {motor_pos:4d}"
    tgt_str = f"TGT = {tgt:4d}"
    d_str = f"D = {delta:+3d}"
    await_str = f"AWAIT = {int(awaiting_step)}"
    cmd_str = f"CMD = {cmd_sent:>1}"

    print(
        f"{state_str} {trial_str} | {pos_str} | {tgt_str} | "
        f"{d_str} | {await_str} | {cmd_str}"
    )

# =========================
# SERIAL SETUP
# =========================

try:
    arduino = serial.Serial(PORT, BAUD, timeout=0.1)
    time.sleep(2)
    serial_alive = True
    set_mode_encoder()
    encoder_disable()
    print("[SERIAL] Connected. Encoder disabled.")
except Exception as e:
    print("[SERIAL][ERROR]", e)

# =========================
# MAIN PROCESS
# =========================

def process_data(data=None):
    global header_printed

    # 1. Always read Arduino first
    read_arduino_messages()

    # 2. Print header once
    if not header_printed:
        print("STATE       TRIAL | POS  | TGT  | D   | AWAIT | CMD")
        print("----------------------------------------------------")
        header_printed = True

    # 3. Run trial logic
    cmd_sent = "-"
    if trial_state == "POSITIONING":
        cmd_sent = step_one_toward_start_target()
        if motor_pos == start_target:
            begin_active_trial()
    else:
        update_trial_logic()

    # 4. Status line (THIS was missing)
    print_status_line(cmd_sent=cmd_sent)

    # 5. Log trial snapshot
    ts = datetime.now().isoformat(timespec="milliseconds")
    trial_log.append(
        (ts, trial_counter, trial_state, motor_pos, start_target, active_target)
    )

    return [0.0]


# =========================
# FINALIZE
# =========================

def finalize():
    print("[FINALIZE] Saving data")
    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)
    dt = h5py.string_dtype("utf-8")

    with h5py.File(fp, "w") as h5:
        meta = h5.create_group("meta")
        meta.attrs["control_mode"] = "ROTARY_ENCODER_DISCRETE"

        motor = h5.create_group("motor")
        if position_log:
            t, p = zip(*position_log)
            motor.create_dataset("pos_t", data=np.array(t, dtype=dt))
            motor.create_dataset("pos", data=np.array(p))

        if step_log:
            t, d, p, s = zip(*step_log)
            motor.create_dataset("step_t", data=np.array(t, dtype=dt))
            motor.create_dataset("step_dir", data=np.array(d))
            motor.create_dataset("step_pos", data=np.array(p))
            motor.create_dataset("step_src", data=np.array(s, dtype=dt))

        if dir_switch_log:
            t, d = zip(*dir_switch_log)
            motor.create_dataset("dir_switch_t", data=np.array(t, dtype=dt))
            motor.create_dataset("dir_switch_dir", data=np.array(d))

        if trial_log:
            t, c, s, p, st, at = zip(*trial_log)
            trial = h5.create_group("trial")
            trial.create_dataset("t", data=np.array(t, dtype=dt))
            trial.create_dataset("counter", data=np.array(c))
            trial.create_dataset("state", data=np.array(s, dtype=dt))
            trial.create_dataset("pos", data=np.array(p))
            trial.create_dataset("start_target", data=np.array(st))
            trial.create_dataset("active_target", data=np.array(at))

    if arduino:
        arduino.close()

    print(f"[FINALIZE] Saved to {fp}")
