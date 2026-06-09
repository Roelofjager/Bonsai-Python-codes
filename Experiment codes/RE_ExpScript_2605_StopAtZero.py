# ============================================================
# Rotary Encoder Trial Script (DISCRETE ENCODER + LOCK MODE)
# ============================================================

import time
import os
import h5py
from datetime import datetime
import numpy as np
import random
import serial
from pathlib import Path

# =========================
# USER SETTINGS
# =========================

PORT = os.getenv("ARDUINO_PORT", "COM3")
BAUD = 115200

BASE_PATH = Path(os.getenv("BONSAI_RECORDINGS_PATH", "./data/recordings"))
RECORDING_SPEC = "260526_RE_S1"  # used in file name; update for each new recording
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

MAX_TRIAL_DURATION = 45.0
HOLD_TIME_REQUIRED = 0
REST_TIME = 3.0
POSITION_TOLERANCE = 0
MAX_TRAVEL = 10
MIN_STEP_INTERVAL_S = 0.02
LICK_WINDOW_S = 2.0

SAVE_NEURAL_DATA = False   # False = training mode, True = recording mode

# =========================
# SUCCESS / REWARD SETTINGS
# =========================

EXPECT_REWARD = True           # set True when lick port is connected

# TTL / lick port parameters
TTL_HIGH_THRESHOLD = 0.5   # digital high threshold
TTL_DEBOUNCE_SAMPLES = 3   # minimum high samples in buffer to count as reward
SAVE_TTL_DATA = False       # save raw TTL buffers

# =========================
# REWARD DELIVERY (Arduino solenoid via relay; Arduino controls duration)
# =========================

ENABLE_REWARD = True
REWARD_FROM_ARDUINO = True  # sanity check: if True, we expect TTL pulses and will attempt rewards

# Reward gate condition during ACTIVE:
# "POSITION" -> reward allowed when position criterion met
# "LICK"     -> reward allowed when lick detected
# "BOTH"     -> reward allowed only when both are true
REWARD_GATE_MODE = "POSITION"   # "LICK" or "BOTH" or "POSITION"

# Success condition for ending the trial:
# "POSITION" -> success when within POSITION_TOLERANCE (and held)
# "LICK"     -> success when lick_detected goes True (TTL pulse)
# "BOTH"     -> success when both are true (position may need hold)
SUCCESS_MODE = "POSITION"   # "POSITION" or "LICK" or "BOTH"

# =========================
# RUN GATE (Bonsai Start button)
# =========================

RUN_ENABLED = False          # trials run only when True
start_pressed_time = None    # timestamp for logs / debugging


# Deferred latch reset so SUCCESS ticks get logged correctly
DEFER_LATCH_RESET = False


# =========================
# INTERNAL STATE
# =========================

serial_alive = False
arduino = None

motor_pos = 0
last_motor_pos = None
awaiting_step = False
awaiting_goto = False
goto_target = None
commanded_target = None   # target accepted by Arduino, but not yet confirmed by POS:
last_cmd_time = 0.0

# Logs
position_log = []
step_log = []
mode_log = []
dir_switch_log = []
trial_log = []


#  Debug and event logs
cmd_log = []          # (ts, cmd_sent)
await_log = []        # (ts, awaiting_step_int)
trial_end_log = []    # (ts, trial_counter, reason)
limit_log = []        # (ts, symbol "+" or "-")
goto_log = []

# Bonsai data logging (RE mode only)
bonsai_data_log = []
bonsai_time_log = []

# TTL (lick port) logging
ttl_data_log = []
ttl_time_log = []

# Reward detection state (latched)
ttl_pulse_detected = False
last_ttl_pulse_time = None  # ISO timestamp string

# Reward delivery latch (one per trial)
reward_delivered = False

# Lick detection latch (set by Bonsai; independent of TTL success flag)
lick_detected = False
last_lick_time = None
last_lick_time_s = None

# Per-trial lick edge memory to avoid repeats while TTL is high
ttl_was_high = False   # tracks previous buffer's high state (coarse edge detect)


trial_state = "REST"
trial_counter = 0
trial_start_time = None
hold_start_time = None
last_trial_end = None
trial_success = False
start_pressed_camera_t_perf = None
positioning_start_time = None
POSITIONING_TIMEOUT_S = 5.0

last_mode_sent = None

start_target = 0
active_target = 0

header_printed = False

# Camera frame logging
camera_frame_log = []  # (frame_number, camera_timestamp, t_wall, t_perf)
latest_camera_frame_number = None
latest_camera_timestamp = None
latest_camera_t_perf = None

# Run start logging
start_pressed_perf = None
start_pressed_camera_frame = None
start_pressed_camera_timestamp = None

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

def deliver_reward() -> bool:
    if not ENABLE_REWARD:
        return False
    ts = datetime.now().isoformat(timespec="milliseconds")
    ok = safe_write(b"W\n") if REWARD_FROM_ARDUINO == False else True
    cmd_log.append((ts, "W" if ok else "W_FAIL"))
    print("[PY] Sent reward W" if ok else "[PY] Reward send failed")
    print((ts, "W" if ok else "W_FAIL"))
    return ok

def reward_gate_is_open(position_ok: bool, lick_ok: bool) -> bool:
    if REWARD_GATE_MODE == "POSITION":
        return position_ok
    if REWARD_GATE_MODE == "LICK":
        return lick_ok
    if REWARD_GATE_MODE == "BOTH":
        return position_ok and lick_ok
    return False

def set_mode_lock():
    global last_mode_sent
    if last_mode_sent != "LOCK":
        safe_write(b"T\n")
        last_mode_sent = "LOCK"

def set_mode_encoder():
    global last_mode_sent
    if last_mode_sent != "ENC":
        safe_write(b"R\n")
        last_mode_sent = "ENC"

def set_mode_bmi():
    global last_mode_sent
    if last_mode_sent != "BMI":
        safe_write(b"N\n")
        last_mode_sent = "BMI"

def go_to_position(target: int) -> bool:
    global awaiting_goto, goto_target, commanded_target

    cmd = f"G{int(target)}\n".encode()
    ok = safe_write(cmd)
    ts = datetime.now().isoformat(timespec="milliseconds")

    cmd_log.append((ts, f"G{target}" if ok else f"G{target}_FAIL"))

    if ok:
        awaiting_goto = True
        goto_target = int(target)
        commanded_target = int(target)
        print(f"[PY] Sent goto G{target}")
    else:
        print(f"[PY] Failed to send goto G{target}")

    return ok
# =========================
# SERIAL PARSER
# =========================

def read_arduino_messages():
    global motor_pos, last_motor_pos, awaiting_step, serial_alive
    global awaiting_goto, goto_target, commanded_target
    global start_target, trial_state

    if not serial_alive or arduino is None:
        return

    try:
        while arduino.in_waiting > 0:
            line = arduino.readline().decode(errors="ignore").strip()
            ts = datetime.now().isoformat(timespec="milliseconds")

            if line.startswith("MODE:"):
                mode_log.append((ts, line.split(":", 1)[1]))

            elif line.startswith("POS:"):
                last_motor_pos = motor_pos
                try:
                    motor_pos = int(line.split(":", 1)[1])
                except Exception:
                    continue

                position_log.append((ts, motor_pos))

                # Arrival at a confirmed position
                awaiting_step = False

                if commanded_target is not None and motor_pos == commanded_target:
                    commanded_target = None

                if awaiting_goto and goto_target is not None and motor_pos == goto_target:
                    reached = goto_target
                    awaiting_goto = False
                    goto_target = None
                    print(f"[PY] Reached goto target {reached}")

            elif line.startswith("STEP:"):
                # Example: "STEP:1 POS:3 SRC:ENC"
                # This means the move was accepted and is heading to POS:3
                parts = line.split()

                direction_token = parts[0].split(":", 1)[1].strip()
                if direction_token in ("F", "1", "+1"):
                    direction = +1
                elif direction_token in ("B", "-1"):
                    direction = -1
                else:
                    try:
                        direction = +1 if int(direction_token) > 0 else -1
                    except Exception:
                        direction = 0

                pos_val = None
                src = None

                for p in parts:
                    if p.startswith("POS:"):
                        try:
                            pos_val = int(p.split(":", 1)[1])
                        except Exception:
                            pos_val = None
                    elif p.startswith("SRC:"):
                        src = p.split(":", 1)[1]

                # IMPORTANT:
                # do NOT set motor_pos here anymore
                # this is only the intended destination
                if pos_val is not None:
                    commanded_target = pos_val
                
                awaiting_step = True
                step_log.append((ts, direction, pos_val, src))

            elif line.startswith("LIMIT:"):
                symbol = line.split(":", 1)[1]
                awaiting_step = False
                commanded_target = None

                limit_log.append((ts, symbol))

                direction = +1 if symbol == "+" else -1
                dir_switch_log.append((ts, direction))
                print(f"[LIMIT] Hit travel limit ({symbol})")

            elif line == "GOTO_BUSY":
                print(f"[ARDUINO WARNING] GOTO_BUSY for target {goto_target}. Retrying next tick.")

                awaiting_step = False
                awaiting_goto = False
                commanded_target = None
                goto_target = None

            elif line in ("INVALID_G_COMMAND", "TARGET_INVALID"):
                print(f"[ARDUINO ERROR] {line} for goto target {goto_target}. Choosing new target.")

                awaiting_step = False
                awaiting_goto = False
                commanded_target = None
                goto_target = None

                if trial_state == "POSITIONING":
                    start_target = choose_random_start_target()
                    print(f"[POSITIONING] New target = {start_target}")

            elif line == "ALREADY_AT_TARGET":
                print("[ARDUINO] Already at target.")

                awaiting_step = False
                awaiting_goto = False
                commanded_target = None

                if goto_target is not None:
                    motor_pos = goto_target

                goto_target = None

            elif line == "MOVE_BUSY":
                print("[ARDUINO WARNING] MOVE_BUSY.")
                awaiting_step = False

            elif line.startswith("REWARD:") or line.startswith("REWARD_DONE") or line.startswith("REWARD_BLOCKED") or line.startswith("REWARD_BUSY"):
                print(f"[ARDUINO] {line}")

            elif line.startswith("MOVE_TO:"):
                # Example: MOVE_TO:-5 SRC:SERIAL_GOTO
                parts = line.split()
                pos_token = parts[0].split(":", 1)[1]
                try:
                    target = int(pos_token)
                    goto_target = target
                    commanded_target = target
                    awaiting_goto = True
                    awaiting_step = True
                except Exception:
                    target = None
                    goto_target = None
                    awaiting_step = False

            elif line.startswith("MOVE_DONE"):
                # Move has finished physically.
                # Usually POS: should already have arrived or will arrive in the same serial burst.
                awaiting_step = False

                if awaiting_goto and goto_target is not None and motor_pos == goto_target:
                    awaiting_goto = False
                    goto_target = None

                if commanded_target is not None and motor_pos == commanded_target:
                    commanded_target = None
            
            elif line.startswith("MODE_CHANGE_BLOCKED"):
                print(f"[ARDUINO WARNING] {line}")

    except Exception:
        serial_alive = False

# =========================
# TRIAL HELPERS
# =========================

def choose_random_start_target():
    left = (-int(0.6 * MAX_TRAVEL), -int(0.2 * MAX_TRAVEL))
    right = (int(0.2 * MAX_TRAVEL), int(0.6 * MAX_TRAVEL))
    return random.randint(*(left if random.random() < 0.5 else right))

def begin_positioning():
    global trial_state, start_target, trial_success, hold_start_time
    global ttl_pulse_detected, last_ttl_pulse_time
    global reward_delivered, lick_detected, last_lick_time, last_lick_time_s
    global ttl_was_high
    global awaiting_step, awaiting_goto, goto_target, commanded_target
    global positioning_start_time
    
    ttl_was_high = False  # reset TTL edge memory at trial start

    trial_state = "POSITIONING"
    trial_success = False
    hold_start_time = None

    # Reset TTL reward latch at start of each trial
    ttl_pulse_detected = False
    last_ttl_pulse_time = None

    # Reset per-trial reward/lick latches
    reward_delivered = False
    lick_detected = False
    last_lick_time = None
    last_lick_time_s = None

    # Initialize goto state for positioning
    awaiting_step = False
    awaiting_goto = False
    goto_target = None
    commanded_target = None
    positioning_start_time = time.perf_counter()

    start_target = choose_random_start_target()
    set_mode_lock()

    print(f"\n=== NEW TRIAL {trial_counter} ===")
    print("[STATE] POSITIONING")
    print(f"[POSITIONING] Target = {start_target}")

def begin_active_trial():
    global trial_state, trial_start_time, trial_success, hold_start_time
    global reward_delivered, lick_detected, last_lick_time, last_lick_time_s
    global ttl_was_high, ttl_pulse_detected, last_ttl_pulse_time
    global awaiting_step, awaiting_goto, goto_target, commanded_target

    ttl_pulse_detected = False  # reset reward latch at ACTIVE entry (extra safety)
    last_ttl_pulse_time = None

    ttl_was_high = False  # reset TTL edge memory at ACTIVE entry

    trial_state = "ACTIVE"
    trial_start_time = time.perf_counter()
    trial_success = False
    hold_start_time = None

    # Reset per-trial latches at ACTIVE entry too (extra safety)
    reward_delivered = False
    lick_detected = False
    last_lick_time = None
    last_lick_time_s = None

    # Reset goto state at ACTIVE entry (extra safety)
    awaiting_step = False
    awaiting_goto = False
    goto_target = None
    commanded_target = None

    set_mode_encoder()
    # safe_write(b"A")  # active enter beep (Arduino must support this)
    print("[STATE] ACTIVE")
    print("[ACTIVE] Mouse controls encoder")

def end_trial(success: bool, reason: str):
    global trial_state, last_trial_end, trial_success, hold_start_time
    global awaiting_step, awaiting_goto, goto_target, commanded_target

    ts = datetime.now().isoformat(timespec="milliseconds")
    trial_end_log.append((ts, trial_counter, reason))

    trial_state = "REST"
    last_trial_end = time.perf_counter()

    trial_success = False
    hold_start_time = None

    awaiting_step = False
    awaiting_goto = False
    goto_target = None
    commanded_target = None

    set_mode_lock()
    print("[STATE] REST")
    print(f"[TRIAL {trial_counter}] {'SUCCESS' if success else 'FAILURE'} ({reason})")

def start_positioning_move():
    global awaiting_goto, goto_target, commanded_target

    if motor_pos == start_target and not awaiting_goto:
        return "="

    if awaiting_goto:
        return "G_WAIT"

    ok = go_to_position(start_target)
    return f"G{start_target}" if ok else "G_FAIL"

# =========================
# TRIAL STATE MACHINE
# =========================

def update_trial_logic():
    global trial_state, last_trial_end
    global trial_counter, trial_success, hold_start_time, trial_start_time
    global ttl_pulse_detected, last_ttl_pulse_time
    global reward_delivered, lick_detected, last_lick_time, last_lick_time_s
    global ttl_was_high
    global DEFER_LATCH_RESET
    global awaiting_step, awaiting_goto, goto_target, commanded_target
    global start_target, positioning_start_time

    now = time.perf_counter()
    cmd_sent = "-"

    if trial_state == "REST":
        set_mode_lock()
        if last_trial_end is None or (now - last_trial_end) >= REST_TIME:
            trial_counter += 1
            begin_positioning()
        return cmd_sent

    if trial_state == "POSITIONING":
        if positioning_start_time is not None and (now - positioning_start_time) > POSITIONING_TIMEOUT_S:
            print(f"[POSITIONING ERROR] Timeout while moving to {start_target}. Retrying with new target.")

            awaiting_step = False
            awaiting_goto = False
            commanded_target = None
            goto_target = None

            start_target = choose_random_start_target()
            positioning_start_time = now

        cmd_sent = start_positioning_move()

        if motor_pos == start_target and not awaiting_goto:
            begin_active_trial()

        return cmd_sent

    if trial_state == "ACTIVE":
        position_ok = abs(motor_pos - active_target) <= POSITION_TOLERANCE
        lick_recent = (last_lick_time_s is not None) and ((now - last_lick_time_s) <= LICK_WINDOW_S)

        # --------------------------
        # 1) Define success condition
        # --------------------------
        if SUCCESS_MODE == "POSITION":
            success_now = position_ok
            hold_required = True
        elif SUCCESS_MODE == "LICK":
            success_now = lick_recent
            hold_required = False
        elif SUCCESS_MODE == "BOTH":
            success_now = (position_ok and lick_recent)
            hold_required = True   # position component should be stable
        else:
            raise ValueError(f"Invalid SUCCESS_MODE: {SUCCESS_MODE}")

         # --------------------------
        # 2) Apply success and hold logic
        # --------------------------
        if success_now:
            if hold_required:
                # Start hold timer when the success condition is first reached
                if not trial_success:
                    trial_success = True
                    hold_start_time = now

                hold_elapsed = now - hold_start_time

                # With HOLD_TIME_REQUIRED = 0, this ends immediately
                if hold_elapsed >= HOLD_TIME_REQUIRED:
                    if (not reward_delivered) and reward_gate_is_open(position_ok, lick_recent):
                        if deliver_reward():
                            reward_delivered = True
                            print("[REWARD] Delivered reward for successful trial")
                        else:
                            print("[REWARD] Failed to deliver reward")

                    end_trial(True, f"SUCCESS_{SUCCESS_MODE}")
                    DEFER_LATCH_RESET = True
                    return cmd_sent

            else:
                # For lick-only success, no hold is needed
                if (not reward_delivered) and reward_gate_is_open(position_ok, lick_recent):
                    if deliver_reward():
                        reward_delivered = True
                        print("[REWARD] Delivered reward for successful trial")
                    else:
                        print("[REWARD] Failed to deliver reward")

                end_trial(True, f"SUCCESS_{SUCCESS_MODE}")
                DEFER_LATCH_RESET = True
                return cmd_sent

        else:
            # Success condition is no longer true, so reset the hold timer
            trial_success = False
            hold_start_time = None

        # --------------------------
        # 3) Timeout
        # --------------------------
        if (now - trial_start_time) >= MAX_TRIAL_DURATION:
            end_trial(False, "TIMEOUT")

            ttl_pulse_detected = False
            lick_detected = False
            reward_delivered = False
            ttl_was_high = False
            last_ttl_pulse_time = None
            last_lick_time_s = None

            awaiting_step = False
            awaiting_goto = False
            goto_target = None
            commanded_target = None

            return cmd_sent

    return cmd_sent

# =========================
# STATUS PRINTING
# =========================

def print_status_line(cmd_sent="-"):
    tgt = start_target if trial_state == "POSITIONING" else active_target
    delta = int(tgt - motor_pos)

    rew = int(ttl_pulse_detected)
    lick = int(lick_detected)
    deliv = int(reward_delivered)

    cmd_tgt = "-" if commanded_target is None else str(commanded_target)

    print(
        f"[{trial_state:<10}] "
        f"TRIAL={trial_counter:3d} | "
        f"POS={motor_pos:4d} | "
        f"TGT={tgt:4d} | "
        f"D={delta:+3d} | "
        f"CMD_TGT={cmd_tgt:>3} | "
        f"AWAIT={int(awaiting_step)} | "
        f"GOTO={int(awaiting_goto)} | "
        f"REW={rew} | "
        f"LICK={lick} | "
        f"DEL={deliv} | "
        f"CMD={cmd_sent}"
    )

# =========================
# SERIAL SETUP
# =========================

try:
    arduino = serial.Serial(PORT, BAUD, timeout=0.2)
    time.sleep(2.0)
    arduino.reset_input_buffer()
    serial_alive = True

    # Read any boot messages for 2 seconds
    t0 = time.time()
    while time.time() - t0 < 2.0:
        if arduino.in_waiting:
            print("[BOOT]", arduino.readline().decode(errors="ignore").strip())

    set_mode_lock()
    print("[SERIAL] Connected. Stage locked (REST).")
except Exception as e:
    print("[SERIAL][ERROR]", e)

# =========================
# CAMERA METADATA PROCESSING (Bonsai hook)
# =========================

def process_camera_frame(data=None):
    """
    Bonsai hook for camera metadata.
    Expects zipped Basler metadata:
    (ImageNumber, Timestamp)

    In Bonsai this comes from:
    PylonCapture -> GrabResult -> ImageNumber
    PylonCapture -> GrabResult -> Timestamp
    zipped together.
    """
    global latest_camera_frame_number
    global latest_camera_timestamp
    global latest_camera_t_perf

    if data is None:
        return 0

    # Bonsai passes a .NET Tuple
    frame_number = int(data.Item1)
    camera_timestamp = int(data.Item2)

    ts_wall = datetime.now().isoformat(timespec="milliseconds")
    ts_perf = time.perf_counter()

    latest_camera_frame_number = frame_number
    latest_camera_timestamp = camera_timestamp
    latest_camera_t_perf = ts_perf

    camera_frame_log.append(
        (frame_number, camera_timestamp, ts_wall, ts_perf)
    )

    return frame_number

# ============================================================
# STARTUP PRINT BLOCK
# ============================================================

print("\n")
print("=" * 125)
print("=== RE HDF5 Test Script ===")
print("=" * 125)
print("Test mode started.")
print(f"[SETTINGS] Travel range: ±{MAX_TRAVEL} steps from center")
print(f"[SETTINGS] Trial duration: {MAX_TRIAL_DURATION} s")
print(f"[SETTINGS] Hold time required for success: {HOLD_TIME_REQUIRED} s")
print(f"[SETTINGS] Position tolerance for success: ±{POSITION_TOLERANCE} steps")
print(f"[SETTINGS] Reward gate mode: {REWARD_GATE_MODE}")
print(f"[INIT] Motor starting position (Python default): {motor_pos}")
if SAVE_NEURAL_DATA:
    print("[INIT] Neural data will be saved (RE mode: Bonsai data passthrough)")
if arduino and serial_alive:
    print(f"[SERIAL] Arduino connected on {PORT} at {BAUD} baud.")
else:
    print("[SERIAL] Arduino not connected.")
print("[SERIAL] Using Rotary Encoder mode.")
print("=" * 91 + "\n")

# ============================================================
# FUNCTION THAT STARTS THE PROCESSING
# ============================================================

def start_run(_=None):
    """
    Bonsai hook: call this once when user presses Start.
    Enables the trial state machine and resets run-related state.
    """
    global RUN_ENABLED, start_pressed_time
    global trial_state, trial_counter, trial_start_time, hold_start_time, last_trial_end, trial_success
    global ttl_pulse_detected, last_ttl_pulse_time, reward_delivered
    global lick_detected, last_lick_time, last_lick_time_s
    global awaiting_step, last_cmd_time
    global header_printed
    global awaiting_goto, goto_target, commanded_target
    global start_pressed_perf, start_pressed_camera_frame, start_pressed_camera_timestamp
    global latest_camera_frame_number, latest_camera_timestamp  
    global latest_camera_t_perf, start_pressed_camera_t_perf
    global positioning_start_time

    RUN_ENABLED = True
    start_pressed_time = datetime.now().isoformat(timespec="milliseconds")
    start_pressed_perf = time.perf_counter()
    start_pressed_camera_frame = latest_camera_frame_number
    start_pressed_camera_timestamp = latest_camera_timestamp
    start_pressed_camera_t_perf = latest_camera_t_perf

    # reset run state so Trial 1 starts clean 
    trial_state = "REST"
    trial_counter = 0
    trial_start_time = None
    hold_start_time = None
    last_trial_end = None
    trial_success = False
    positioning_start_time = None

    # Reset latches
    ttl_pulse_detected = False
    last_ttl_pulse_time = None
    reward_delivered = False
    lick_detected = False
    last_lick_time = None
    last_lick_time_s = None

    # Command gating
    awaiting_step = False
    last_cmd_time = 0.0
    awaiting_goto = False
    goto_target = None
    commanded_target = None

    # Force header reprint after start
    header_printed = False

    # Safety: lock stage at start
    set_mode_lock()

    print("\n[RUN] Start pressed. Run enabled. State reset. Beginning trials.\n")
    print(f"[RUN] Start frame = {start_pressed_camera_frame}")
    print(f"[RUN] Start camera timestamp = {start_pressed_camera_timestamp}")


# =========================
# MAIN PROCESS (Bonsai hook)
# =========================

def process_data(data=None):
    global header_printed
    global RUN_ENABLED
    global DEFER_LATCH_RESET
    global ttl_pulse_detected, last_ttl_pulse_time, lick_detected, last_lick_time, last_lick_time_s, ttl_was_high

    read_arduino_messages()

    if not RUN_ENABLED:
        if not header_printed:
            print("\n" + "=" * 91)
            print("Waiting for Start... (press the Start button (S) in Bonsai to begin)")
            print("Warning: only press S after the ScanConnectedAmplifiers calibration message coming from the acquisition board in this terminal.")
            print("This will take around 50 seconds. If the message doesn't appear, restarting Bonsai until it works is the most straightforward approach.")
            print("When ending the simulation, it is necessary to press the 'End' button in Bonsai to trigger the finalize() function and save the data collected so far. If you just stop the script without pressing 'End', the data will be lost.")
            print("=" * 91 + "\n")
            
            header_printed = True
        return [0.0]

    # Log Bonsai neural data (RE mode: just save, never interpret)
    if SAVE_NEURAL_DATA and data is not None:
        ts_b = datetime.now().isoformat(timespec="milliseconds")
        arr = np.asarray(data)
        bonsai_time_log.append(ts_b)
        bonsai_data_log.append(arr.copy())

    

    if not header_printed:
        print("STATE       TRIAL | POS  | TGT  | D   | CMD_TGT | AWAIT | GOTO | REW | LICK | DEL | CMD")
        print("-----------------------------------------------------------------------")
        header_printed = True

    cmd_sent = update_trial_logic()
    print_status_line(cmd_sent)

    ts = datetime.now().isoformat(timespec="milliseconds")

    #  per-tick debug logs
    cmd_log.append((ts, cmd_sent))
    await_log.append((ts, int(awaiting_step)))
    goto_log.append((ts, int(awaiting_goto)))

    # Existing trial log row
    trial_log.append(
        (
            ts,
            trial_counter,
            trial_state,
            motor_pos,
            start_target,
            active_target,
            int(ttl_pulse_detected),
            last_ttl_pulse_time if last_ttl_pulse_time is not None else "",
            int(lick_detected),
            last_lick_time if last_lick_time is not None else "",
            int(reward_delivered)
        )
    )

    if DEFER_LATCH_RESET:
        ttl_pulse_detected = False
        lick_detected = False
        ttl_was_high = False
        last_lick_time_s = None
        DEFER_LATCH_RESET = False
        

    return [0.0]

# ========================
# TTL BUFFER PROCESSING (Bonsai hook)
# ========================

def process_ttl(data):
    global ttl_pulse_detected, last_ttl_pulse_time
    global lick_detected, last_lick_time, last_lick_time_s
    global ttl_was_high
    global trial_state

    if not EXPECT_REWARD:
        raise RuntimeError("Received TTL data but EXPECT_REWARD is False. Check settings.")
    if data is None:
        return 0

    arr = np.asarray(data)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D TTL data array, got shape {arr.shape}")

    ts = datetime.now().isoformat(timespec="milliseconds")

    # Always log raw TTL buffers if enabled, regardless of trial state
    if SAVE_TTL_DATA:
        ttl_time_log.append(ts)
        ttl_data_log.append(arr.copy())

    # Consider this buffer "high" if enough samples are high
    high_count = int(np.sum(arr >= TTL_HIGH_THRESHOLD))
    buffer_is_high = (high_count >= TTL_DEBOUNCE_SAMPLES)

    # Edge detect at buffer level: low -> high transition
    new_pulse = (buffer_is_high and not ttl_was_high)
    ttl_was_high = buffer_is_high

    if not new_pulse:
        return 0

    # IMPORTANT: Only count licks during ACTIVE
    if trial_state != "ACTIVE":
        # We saw a TTL edge, but it happened outside ACTIVE.
        # Ignore it for success/reward gating to prevent carry-over into the next trial.
        return 0

    # Treat TTL pulse as lick event (for this trial)
    if not lick_detected:
        print("[LICK] Detected from TTL")
    lick_detected = True
    last_lick_time = ts
    last_lick_time_s = time.perf_counter()

    # If you still want ttl_pulse_detected for logging/success:
    ttl_pulse_detected = True
    last_ttl_pulse_time = ts

    return 1





# =========================
# FINALIZE
# =========================

def finalize():
    print("[FINALIZE] Saving data")
    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    dt_str = h5py.string_dtype("utf-8")

    with h5py.File(fp, "w") as h5:
        meta = h5.create_group("meta")
        meta.attrs["control_mode"] = "ROTARY_ENCODER_DISCRETE_LOCKED"
        meta.attrs["max_trial_duration_s"] = MAX_TRIAL_DURATION
        meta.attrs["hold_time_required_s"] = HOLD_TIME_REQUIRED
        meta.attrs["rest_time_s"] = REST_TIME
        meta.attrs["position_tolerance"] = POSITION_TOLERANCE
        meta.attrs["max_travel"] = MAX_TRAVEL
        meta.attrs["script"] = "Discrete_Rotary_Encoder"
        meta.attrs["save_neural_data"] = SAVE_NEURAL_DATA
        meta.attrs["save_ttl_data"] = SAVE_TTL_DATA
        meta.attrs["expect_reward"] = EXPECT_REWARD
        meta.attrs["ttl_high_threshold"] = TTL_HIGH_THRESHOLD
        meta.attrs["ttl_debounce_samples"] = TTL_DEBOUNCE_SAMPLES
        meta.attrs["reward_gate_mode"] = REWARD_GATE_MODE

        run = h5.create_group("run")
        run.attrs["start_pressed_time"] = start_pressed_time if start_pressed_time is not None else ""
        run.attrs["start_pressed_perf"] = start_pressed_perf if start_pressed_perf is not None else np.nan
        run.attrs["start_pressed_camera_frame"] = start_pressed_camera_frame if start_pressed_camera_frame is not None else -1
        run.attrs["start_pressed_camera_timestamp"] = start_pressed_camera_timestamp if start_pressed_camera_timestamp is not None else -1
        run.attrs["start_pressed_camera_t_perf"] = start_pressed_camera_t_perf if start_pressed_camera_t_perf is not None else np.nan

        motor = h5.create_group("motor")
        if position_log:
            t, p = zip(*position_log)
            motor.create_dataset("pos_t", data=np.array(t, dtype=dt_str))
            motor.create_dataset("pos", data=np.array(p))

        if step_log:
            t, d, p, s = zip(*step_log)
            motor.create_dataset("step_t", data=np.array(t, dtype=dt_str))
            motor.create_dataset("step_dir", data=np.array(d))
            motor.create_dataset("step_pos", data=np.array(p))
            motor.create_dataset("step_src", data=np.array(s, dtype=dt_str))

        if dir_switch_log:
            t, d = zip(*dir_switch_log)
            motor.create_dataset("dir_switch_t", data=np.array(t, dtype=dt_str))
            motor.create_dataset("dir_switch_dir", data=np.array(d))

        #  limit events
        if limit_log:
            t_lim, sym = zip(*limit_log)
            motor.create_dataset("limit_t", data=np.array(t_lim, dtype=dt_str))
            motor.create_dataset("limit_symbol", data=np.array(sym, dtype=dt_str))

        if trial_log:
            t, c, s, p, st, at, rew, rwt, lick, lwt, deliv = zip(*trial_log)
            trial = h5.create_group("trial")
            trial.create_dataset("t", data=np.array(t, dtype=dt_str))
            trial.create_dataset("counter", data=np.array(c))
            trial.create_dataset("state", data=np.array(s, dtype=dt_str))
            trial.create_dataset("pos", data=np.array(p))
            trial.create_dataset("start_target", data=np.array(st))
            trial.create_dataset("active_target", data=np.array(at))
            trial.create_dataset("ttl_pulse_detected", data=np.array(rew, dtype=int))
            trial.create_dataset("ttl_pulse_time", data=np.array(rwt, dtype=dt_str))
            trial.create_dataset("lick_detected", data=np.array(lick, dtype=int))
            trial.create_dataset("lick_time", data=np.array(lwt, dtype=dt_str))
            trial.create_dataset("reward_delivered", data=np.array(deliv, dtype=int))

        #  trial end reasons
        if trial_end_log:
            t_end, c_end, r_end = zip(*trial_end_log)
            trial = h5.require_group("trial")
            trial.create_dataset("end_t", data=np.array(t_end, dtype=dt_str))
            trial.create_dataset("end_counter", data=np.array(c_end))
            trial.create_dataset("end_reason", data=np.array(r_end, dtype=dt_str))

        #  debug group for per-tick cmd/awaiting_step
        if cmd_log or await_log:
            debug = h5.create_group("debug")
            if cmd_log:
                t_cmd, cmd = zip(*cmd_log)
                debug.create_dataset("cmd_t", data=np.array(t_cmd, dtype=dt_str))
                debug.create_dataset("cmd", data=np.array(cmd, dtype=dt_str))
            if await_log:
                t_aw, aw = zip(*await_log)
                debug.create_dataset("await_t", data=np.array(t_aw, dtype=dt_str))
                debug.create_dataset("awaiting_step", data=np.array(aw, dtype=int))
            if goto_log:
                t_go, go = zip(*goto_log)
                debug.create_dataset("goto_t", data=np.array(t_go, dtype=dt_str))
                debug.create_dataset("awaiting_goto", data=np.array(go, dtype=int))

        # ------------------------------------------------
        # Raw Bonsai neural data (RE mode, optional)
        # ------------------------------------------------
        if SAVE_NEURAL_DATA and bonsai_data_log:
            raw = np.stack(bonsai_data_log, axis=0)
            h5.create_dataset("bonsai/raw_data", data=raw)
            h5.create_dataset(
                "bonsai/raw_timestamps",
                data=np.array(bonsai_time_log, dtype=dt_str)
            )

        # ------------------------------------------------
        # TTL data (lick port)
        # ------------------------------------------------
        if SAVE_TTL_DATA and ttl_data_log:
            ttl = np.stack(ttl_data_log, axis=0)
            h5.create_dataset("bonsai/ttl_data", data=ttl)
            h5.create_dataset(
                "bonsai/ttl_timestamps",
                data=np.array(ttl_time_log, dtype=dt_str)
            )
        
        # ------------------------------------------------
        # Camera frame metadata
        # ------------------------------------------------
        if camera_frame_log:
            fnum, cts, twall, tperf = zip(*camera_frame_log)

            cam = h5.create_group("camera")
            cam.create_dataset("frame_number", data=np.array(fnum, dtype=int))
            cam.create_dataset("camera_timestamp", data=np.array(cts, dtype=np.int64))
            cam.create_dataset("t_wall", data=np.array(twall, dtype=dt_str))
            cam.create_dataset("t_perf", data=np.array(tperf))

    if arduino:
        arduino.close()

    print(f"[FINALIZE] Saved to {fp}")
