# ============================================================
# Rotary Encoder Trial Script
# Same trial structure as BMI:
#   REST -> POSITIONING (Python moves to random start) -> ACTIVE (mouse encoder) -> REST
# ============================================================

import time
import os
import h5py
from datetime import datetime
import numpy as np
import random

# =========================
# USER SETTINGS
# =========================

PORT = "COM3"
BAUD = 115200

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "ROTARY_ENCODER_TRIALS"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

# Trial parameters (match BMI logic)
MAX_TRIAL_DURATION = 45.0
HOLD_TIME_REQUIRED = 1.0
REST_TIME = 10.0
POSITION_TOLERANCE = 2

# Random start positioning range (like BMI code)
MAX_TRAVEL = 30

# Safety pacing for sending step commands during POSITIONING
MIN_STEP_INTERVAL_S = 0.02

# =========================
# INTERNAL STATE
# =========================

serial_alive = False
arduino = None

# Arduino position tracking
motor_pos = 0
last_motor_pos = None
awaiting_step = False
last_cmd_time = 0.0

# Logs
position_log = []   # (timestamp, position) for any POS change and also for STEP events
step_log = []       # (timestamp, direction, position, src) from STEP lines
mode_log = []       # (timestamp, mode_string)

# Trial log (one snapshot per process_data call)
trial_log = []      # (timestamp, trial_counter, trial_state, motor_pos, start_target, active_target)

# Trial state
trial_state = "REST"          # REST | POSITIONING | ACTIVE
trial_counter = 0
trial_start_time = None
hold_start_time = None
last_trial_end = None
trial_success = False

# Targets
start_target = 0              # where we move during POSITIONING (random)
active_target = 0             # goal during ACTIVE, typically 0 (home)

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
        return False


def set_mode_encoder():
    # 'R' sets encoder mode in your sketch
    safe_write(b"R\n")


def set_mode_bmi():
    # 'N' sets BMI mode in your sketch
    safe_write(b"N\n")


def read_arduino_messages():
    """
    Reads lines and updates:
      - motor_pos on POS:
      - awaiting_step cleared when POS changes
      - logs STEP events with direction and src
    """
    global motor_pos, last_motor_pos, awaiting_step, serial_alive

    if not serial_alive or arduino is None:
        return

    try:
        while arduino.in_waiting > 0:
            line = arduino.readline().decode(errors="ignore").strip()
            ts = datetime.now().isoformat(timespec="milliseconds")

            # MODE line
            if line.startswith("MODE:"):
                mode = line.split(":", 1)[1]
                mode_log.append((ts, mode))

            # POS line
            elif line.startswith("POS:"):
                try:
                    pos_val = int(line.split(":", 1)[1])
                except Exception:
                    continue

                last_motor_pos = motor_pos
                motor_pos = pos_val

                # log position update
                position_log.append((ts, motor_pos))

                # clear awaiting step if changed
                if last_motor_pos is None or motor_pos != last_motor_pos:
                    awaiting_step = False

            # STEP line
            elif line.startswith("STEP:"):
                # Expected: STEP:+1 POS:17 SRC:ENC   OR   STEP:-1 POS:5 SRC:BMI
                parts = line.split()
                direction = None
                pos_val = None
                src = None

                try:
                    direction = int(parts[0].split(":")[1])
                except Exception:
                    direction = None

                for p in parts:
                    if p.startswith("POS:"):
                        try:
                            pos_val = int(p.split(":")[1])
                        except Exception:
                            pos_val = None
                    if p.startswith("SRC:"):
                        src = p.split(":", 1)[1]

                if pos_val is not None:
                    last_motor_pos = motor_pos
                    motor_pos = pos_val
                    position_log.append((ts, motor_pos))
                    if last_motor_pos is None or motor_pos != last_motor_pos:
                        awaiting_step = False

                step_log.append((ts, direction, pos_val, src))

            else:
                # ignore other lines
                pass

    except Exception:
        serial_alive = False


# =========================
# TRIAL HELPERS
# =========================

def choose_random_start_target():
    left_range = (-int(0.75 * MAX_TRAVEL), -int(0.25 * MAX_TRAVEL))
    right_range = (int(0.25 * MAX_TRAVEL), int(0.75 * MAX_TRAVEL))
    return random.randint(*(left_range if random.random() < 0.5 else right_range))


def begin_positioning():
    """
    Start a new trial:
      - choose random start target
      - switch Arduino to BMI mode so Python can move it
    """
    global trial_state, start_target, trial_success, hold_start_time

    trial_state = "POSITIONING"
    trial_success = False
    hold_start_time = None

    start_target = choose_random_start_target()

    print(f"\n=== NEW TRIAL {trial_counter} ===")
    print(f"[TRIAL] POSITIONING to random start target: {start_target}")

    # make sure Arduino accepts F/B
    set_mode_bmi()


def begin_active_trial():
    """
    After reaching random start:
      - switch Arduino to ENCODER mode so mouse controls it
      - set ACTIVE timer
    """
    global trial_state, trial_start_time, trial_success, hold_start_time

    trial_state = "ACTIVE"
    trial_start_time = time.perf_counter()
    trial_success = False
    hold_start_time = None

    # mouse control
    set_mode_encoder()

    print("[TRIAL] ACTIVE (mouse encoder control)")


def end_trial(success: bool):
    global trial_state, last_trial_end, trial_success

    trial_state = "REST"
    trial_success = False
    last_trial_end = time.perf_counter()

    if success:
        print(f"[TRIAL {trial_counter}] SUCCESS")
    else:
        print(f"[TRIAL {trial_counter}] FAILURE")


def step_one_toward_start_target() -> str:
    """
    One step per call toward start_target.
    Uses awaiting_step gating based on POS updates.
    """
    global awaiting_step, last_cmd_time

    delta = int(start_target - motor_pos)

    if delta == 0:
        return "-"

    if awaiting_step:
        return "."

    now = time.perf_counter()
    if (now - last_cmd_time) < MIN_STEP_INTERVAL_S:
        return "."

    cmd = b"F" if delta > 0 else b"B"
    ok = safe_write(cmd)
    if ok:
        awaiting_step = True
        last_cmd_time = now
        return cmd.decode("ascii")
    return "X"


def update_trial_logic():
    """
    Matches BMI structure:
      REST -> POSITIONING -> ACTIVE -> REST
    In POSITIONING: Python moves stage to random start
    In ACTIVE: mouse encoder must bring it to active_target (default 0) and hold
    """
    global trial_counter, trial_state, trial_success, hold_start_time

    now = time.perf_counter()

    # REST
    if trial_state == "REST":
        if last_trial_end is None or (now - last_trial_end) >= REST_TIME:
            trial_counter += 1
            begin_positioning()
        return

    # POSITIONING
    if trial_state == "POSITIONING":
        # move one step per call
        cmd = step_one_toward_start_target()

        # when reached, go ACTIVE
        if motor_pos == start_target:
            begin_active_trial()

        return

    # ACTIVE
    if trial_state == "ACTIVE":
        # success if near active_target and held
        if abs(motor_pos - active_target) <= POSITION_TOLERANCE:
            if not trial_success:
                trial_success = True
                hold_start_time = now
            else:
                if hold_start_time is not None and (now - hold_start_time) >= HOLD_TIME_REQUIRED:
                    end_trial(success=True)
                    return
        else:
            trial_success = False
            hold_start_time = None

        # timeout
        if trial_start_time is not None and (now - trial_start_time) >= MAX_TRIAL_DURATION:
            end_trial(success=False)
            return


def print_status_line(cmd_sent="-"):
    """
    Similar style to your BMI prints.
    """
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

    print(f"{state_str} {trial_str} | {pos_str} | {tgt_str} | {d_str} | {await_str} | {cmd_str}")


# =========================
# SERIAL SETUP
# =========================

try:
    import serial
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)
    serial_alive = True
    print("[SERIAL] Connected")

    # Start in encoder mode by default
    set_mode_encoder()
    print("[SERIAL] Set to ENCODER mode")

except Exception as e:
    print("[SERIAL][ERROR]", e)
    arduino = None
    serial_alive = False


# =========================
# MAIN PROCESS FUNCTION
# =========================

header_printed = False

def process_data(data=None):
    """
    Called by Bonsai.
    We do not control motor during ACTIVE.
    During POSITIONING we DO send F/B to move to random start (BMI mode only).
    """
    global header_printed

    if not serial_alive or arduino is None:
        return [0.0]

    # read Arduino messages first so motor_pos is current
    read_arduino_messages()

    if not header_printed:
        print("STATE       TRIAL | POS  | TGT  | D   | AWAIT | CMD")
        print("----------------------------------------------------")
        header_printed = True

    # run trial state machine
    prev_state = trial_state

    # For printing cmd in POSITIONING, we need to know what we sent
    cmd_sent = "-"

    if trial_state == "POSITIONING":
        # update_trial_logic will call step_one_toward_start_target again,
        # but we want exactly one step per process call.
        # So do it here and do the transition logic here too.
        cmd_sent = step_one_toward_start_target()

        if motor_pos == start_target:
            begin_active_trial()

    else:
        update_trial_logic()

    # status print
    print_status_line(cmd_sent=cmd_sent)

    # trial snapshot log (one per call)
    ts = datetime.now().isoformat(timespec="milliseconds")
    trial_log.append((ts, trial_counter, trial_state, int(motor_pos), int(start_target), int(active_target)))

    return [0.0]


# =========================
# FINALIZE
# =========================

def finalize():
    print("[FINALIZE] Saving rotary encoder trial data")

    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(fp, "w") as h5:

        meta = h5.create_group("meta")
        meta.attrs["control_mode"] = "ROTARY_ENCODER_TRIALS"
        meta.attrs["max_travel"] = MAX_TRAVEL
        meta.attrs["position_tolerance"] = POSITION_TOLERANCE
        meta.attrs["hold_time_required_s"] = HOLD_TIME_REQUIRED
        meta.attrs["rest_time_s"] = REST_TIME
        meta.attrs["max_trial_duration_s"] = MAX_TRIAL_DURATION

        grp_motor = h5.create_group("motor")

        # Position log
        if position_log:
            times, positions = zip(*position_log)
            grp_motor.create_dataset("position_timestamps", data=np.array(times, dtype=dt))
            grp_motor.create_dataset("position_steps", data=np.array(positions, dtype=int))

        # Step events
        if step_log:
            ts, direction, pos, src = zip(*step_log)
            grp_motor.create_dataset("step_timestamps", data=np.array(ts, dtype=dt))
            grp_motor.create_dataset("step_direction", data=np.array(direction, dtype=int))
            grp_motor.create_dataset("step_position", data=np.array(pos, dtype=int))
            grp_motor.create_dataset("step_src", data=np.array(src, dtype=dt))

        # Mode log
        if mode_log:
            ts, modes = zip(*mode_log)
            grp_motor.create_dataset("mode_timestamps", data=np.array(ts, dtype=dt))
            grp_motor.create_dataset("mode_values", data=np.array(modes, dtype=dt))

        # Trial log (one entry per process_data call)
        if trial_log:
            ts, tid, state, pos, stgt, atgt = zip(*trial_log)
            grp_trial = h5.create_group("trial")
            grp_trial.create_dataset("timestamps", data=np.array(ts, dtype=dt))
            grp_trial.create_dataset("trial_counter", data=np.array(tid, dtype=int))
            grp_trial.create_dataset("state", data=np.array(state, dtype=dt))
            grp_trial.create_dataset("position", data=np.array(pos, dtype=int))
            grp_trial.create_dataset("start_target", data=np.array(stgt, dtype=int))
            grp_trial.create_dataset("active_target", data=np.array(atgt, dtype=int))

    if arduino is not None:
        try:
            arduino.close()
        except Exception:
            pass

    print(f"[FINALIZE] Saved to {fp}")
