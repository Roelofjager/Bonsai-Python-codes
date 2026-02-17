# ============================================================
# Rotary Encoder Trial Script (DISCRETE ENCODER + LOCK MODE)
# Updated changes included:
# 1) Fix STEP parsing (no int("F") errors)
# 2) Log LIMIT events + clear awaiting_step on LIMIT
# 3) Log per-tick cmd_sent and awaiting_step to HDF5 (debug group)
# 4) Log trial end reasons (SUCCESS vs TIMEOUT) to HDF5
# 5) "Nice printing" preserved (update_trial_logic returns cmd_sent)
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

SAVE_NEURAL_DATA = True   # False = training mode, True = recording mode

# =========================
# SUCCESS / REWARD SETTINGS
# =========================

USE_POSITION_FOR_SUCCESS = True
USE_REWARD_FOR_SUCCESS = False  # set True when TTL defines success
EXPECT_REWARD = False           # set True when lick port is connected

# TTL / lick port parameters
TTL_HIGH_THRESHOLD = 0.5   # digital high threshold
TTL_DEBOUNCE_SAMPLES = 3   # minimum high samples in buffer to count as reward
SAVE_TTL_DATA = True       # save raw TTL buffers

# =========================
# REWARD DELIVERY (Arduino solenoid via relay; Arduino controls duration)
# =========================

ENABLE_REWARD = True

# Reward gate condition during ACTIVE:
# "POSITION" -> reward allowed when position criterion met
# "LICK"     -> reward allowed when lick detected
# "BOTH"     -> reward allowed only when both are true
REWARD_GATE_MODE = "POSITION"   # "LICK" or "BOTH"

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

# NEW: Debug and event logs
cmd_log = []          # (ts, cmd_sent)
await_log = []        # (ts, awaiting_step_int)
trial_end_log = []    # (ts, trial_counter, reason)
limit_log = []        # (ts, symbol "+" or "-")

# Bonsai data logging (RE mode only)
bonsai_data_log = []
bonsai_time_log = []

# TTL (lick port) logging
ttl_data_log = []
ttl_time_log = []

# Reward detection state (latched)
reward_detected = False
last_reward_time = None  # ISO timestamp string

# Reward delivery latch (one per trial)
reward_delivered = False

# Lick detection latch (set by Bonsai; independent of TTL success flag)
lick_detected = False
last_lick_time = None

trial_state = "REST"
trial_counter = 0
trial_start_time = None
hold_start_time = None
last_trial_end = None
trial_success = False

start_target = 0
active_target = 0

header_printed = False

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
    """
    Trigger solenoid reward. Arduino enforces fixed duration.
    """
    if not ENABLE_REWARD:
        return False
    return safe_write(b"W")

def reward_gate_is_open(position_ok: bool) -> bool:
    if REWARD_GATE_MODE == "POSITION":
        return position_ok
    if REWARD_GATE_MODE == "LICK":
        return lick_detected
    if REWARD_GATE_MODE == "BOTH":
        return position_ok and lick_detected
    return False

def set_mode_encoder():
    safe_write(b"R\n")

def set_mode_bmi():
    safe_write(b"N\n")

def set_mode_lock():
    safe_write(b"T\n")

# =========================
# SERIAL PARSER
# =========================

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

            elif line.startswith("POS:"):
                last_motor_pos = motor_pos
                try:
                    motor_pos = int(line.split(":", 1)[1])
                except Exception:
                    continue
                position_log.append((ts, motor_pos))
                awaiting_step = False

            elif line.startswith("STEP:"):
                # Example: "STEP:F POS:12 SRC:BMI"
                parts = line.split()

                # parts[0] is "STEP:F" or "STEP:B"
                direction_token = parts[0].split(":", 1)[1].strip()  # e.g. "F", "B", "1", "-1"
                if direction_token in ("F", "1", "+1"):
                    direction = +1
                elif direction_token in ("B", "-1"):
                    direction = -1
                else:
                    # fallback: try int, otherwise treat unknown as 0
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

                if pos_val is not None:
                    motor_pos = pos_val
                    position_log.append((ts, motor_pos))

                step_log.append((ts, direction, pos_val, src))
                awaiting_step = False

            elif line.startswith("LIMIT:"):
                symbol = line.split(":", 1)[1]
                awaiting_step = False  # IMPORTANT: command rejected, unblock

                limit_log.append((ts, symbol))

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

def begin_positioning():
    global trial_state, start_target, trial_success, hold_start_time
    global reward_detected, last_reward_time
    global reward_delivered, lick_detected, last_lick_time

    trial_state = "POSITIONING"
    trial_success = False
    hold_start_time = None

    # Reset TTL reward latch at start of each trial
    reward_detected = False
    last_reward_time = None

    # Reset per-trial reward/lick latches
    reward_delivered = False
    lick_detected = False
    last_lick_time = None

    start_target = choose_random_start_target()
    set_mode_bmi()

    print(f"\n=== NEW TRIAL {trial_counter} ===")
    print("[STATE] POSITIONING")
    print(f"[POSITIONING] Target = {start_target}")

def begin_active_trial():
    global trial_state, trial_start_time, trial_success, hold_start_time
    global reward_delivered, lick_detected, last_lick_time

    trial_state = "ACTIVE"
    trial_start_time = time.perf_counter()
    trial_success = False
    hold_start_time = None

    # Reset per-trial latches at ACTIVE entry too (extra safety)
    reward_delivered = False
    lick_detected = False
    last_lick_time = None

    set_mode_encoder()
    # safe_write(b"A")  # active enter beep (Arduino must support this)
    print("[STATE] ACTIVE")
    print("[ACTIVE] Mouse controls encoder")

def end_trial(success: bool, reason: str):
    global trial_state, last_trial_end, trial_success, hold_start_time

    ts = datetime.now().isoformat(timespec="milliseconds")
    trial_end_log.append((ts, trial_counter, reason))

    trial_state = "REST"
    last_trial_end = time.perf_counter()

    trial_success = False
    hold_start_time = None

    # safe_write(b"a")  # rest enter beep (Arduino must support this)
    set_mode_lock()
    print("[STATE] REST")
    print(f"[TRIAL {trial_counter}] {'SUCCESS' if success else 'FAILURE'} ({reason})")

def step_one_toward_start_target():
    global awaiting_step, last_cmd_time

    if motor_pos <= -MAX_TRAVEL:
        return "<"
    if motor_pos >= MAX_TRAVEL:
        return ">"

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

# =========================
# TRIAL STATE MACHINE
# =========================

def update_trial_logic():
    global trial_counter, trial_success, hold_start_time
    global reward_detected
    global reward_delivered, lick_detected

    now = time.perf_counter()
    cmd_sent = "-"

    if trial_state == "REST":
        set_mode_lock()
        if last_trial_end is None or (now - last_trial_end) >= REST_TIME:
            trial_counter += 1
            begin_positioning()
        return cmd_sent

    if trial_state == "POSITIONING":
        cmd_sent = step_one_toward_start_target()
        if motor_pos == start_target:
            begin_active_trial()
        return cmd_sent

    if trial_state == "ACTIVE":
        position_ok = abs(motor_pos - active_target) <= POSITION_TOLERANCE

        success_now = True
        if USE_POSITION_FOR_SUCCESS:
            success_now &= position_ok
        if USE_REWARD_FOR_SUCCESS:
            success_now &= reward_detected

        if success_now:
            if not trial_success:
                trial_success = True
                hold_start_time = now
            elif (now - hold_start_time) >= HOLD_TIME_REQUIRED:
                if (not reward_delivered) and reward_gate_is_open(position_ok):
                    if deliver_reward():
                        reward_delivered = True
                        print("[REWARD] Delivered reward for successful trial")
                    else:
                        print("[REWARD] Failed to deliver reward (serial issue)")

                end_trial(True, "SUCCESS")

                # Consume latches
                reward_detected = False
                lick_detected = False
        else:
            trial_success = False
            hold_start_time = None

        if (now - trial_start_time) >= MAX_TRIAL_DURATION:
            end_trial(False, "TIMEOUT")
            reward_detected = False
            lick_detected = False
            reward_delivered = False

    return cmd_sent

# =========================
# STATUS PRINTING
# =========================

def print_status_line(cmd_sent="-"):
    tgt = start_target if trial_state == "POSITIONING" else active_target
    delta = int(tgt - motor_pos)

    rew = int(reward_detected)
    lick = int(lick_detected)
    deliv = int(reward_delivered)

    print(
        f"[{trial_state:<10}] "
        f"TRIAL={trial_counter:3d} | "
        f"POS={motor_pos:4d} | "
        f"TGT={tgt:4d} | "
        f"D={delta:+3d} | "
        f"AWAIT={int(awaiting_step)} | "
        f"REW={rew} | "
        f"LICK={lick} | "
        f"DEL={deliv} | "
        f"CMD={cmd_sent}"
    )

# =========================
# SERIAL SETUP
# =========================

try:
    arduino = serial.Serial(PORT, BAUD, timeout=0.1)
    time.sleep(2)
    serial_alive = True
    set_mode_lock()
    print("[SERIAL] Connected. Stage locked (REST).")
except Exception as e:
    print("[SERIAL][ERROR]", e)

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

# =========================
# MAIN PROCESS (Bonsai hook)
# =========================

def process_data(data=None):
    global header_printed

    # Log Bonsai neural data (RE mode: just save, never interpret)
    if SAVE_NEURAL_DATA and data is not None:
        ts_b = datetime.now().isoformat(timespec="milliseconds")
        arr = np.asarray(data)
        bonsai_time_log.append(ts_b)
        bonsai_data_log.append(arr.copy())

    read_arduino_messages()

    if not header_printed:
        print("STATE       TRIAL | POS  | TGT  | D   | AWAIT | REW | LICK | DEL | CMD")
        print("-----------------------------------------------------------------------")
        header_printed = True

    cmd_sent = update_trial_logic()
    print_status_line(cmd_sent)

    ts = datetime.now().isoformat(timespec="milliseconds")

    # NEW: per-tick debug logs
    cmd_log.append((ts, cmd_sent))
    await_log.append((ts, int(awaiting_step)))

    # Existing trial log row
    trial_log.append(
        (
            ts,
            trial_counter,
            trial_state,
            motor_pos,
            start_target,
            active_target,
            int(reward_detected),
            last_reward_time if last_reward_time is not None else "",
            int(lick_detected),
            last_lick_time if last_lick_time is not None else "",
            int(reward_delivered)
        )
    )

    return [0.0]

# ========================
# TTL BUFFER PROCESSING (Bonsai hook)
# ========================

def process_ttl(data):
    """
    Bonsai TTL Exec entry point.
    Called independently of process_data().
    Latches reward_detected until consumed by trial logic.
    """
    global reward_detected, last_reward_time

    if not EXPECT_REWARD:
        return
    if data is None:
        return

    arr = np.asarray(data)
    if arr.ndim != 1:
        return

    ts = datetime.now().isoformat(timespec="milliseconds")

    if SAVE_TTL_DATA:
        ttl_time_log.append(ts)
        ttl_data_log.append(arr.copy())

    high = arr >= TTL_HIGH_THRESHOLD
    if np.sum(high) >= TTL_DEBOUNCE_SAMPLES:
        if not reward_detected:
            print("[REWARD] Detected reward TTL signal")
        reward_detected = True
        last_reward_time = ts

def process_lick(data=None):
    """
    Bonsai hook for lick detection.
    Call this when a lick is detected; latches lick_detected.
    """
    global lick_detected, last_lick_time

    if data is None:
        return

    if not lick_detected:
        print("[LICK] Detected")

    lick_detected = True
    last_lick_time = datetime.now().isoformat(timespec="milliseconds")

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
        meta.attrs["use_position_for_success"] = USE_POSITION_FOR_SUCCESS
        meta.attrs["use_reward_for_success"] = USE_REWARD_FOR_SUCCESS
        meta.attrs["expect_reward"] = EXPECT_REWARD
        meta.attrs["ttl_high_threshold"] = TTL_HIGH_THRESHOLD
        meta.attrs["ttl_debounce_samples"] = TTL_DEBOUNCE_SAMPLES
        meta.attrs["reward_gate_mode"] = REWARD_GATE_MODE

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

        # NEW: limit events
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
            trial.create_dataset("reward_detected", data=np.array(rew, dtype=int))
            trial.create_dataset("reward_time", data=np.array(rwt, dtype=dt_str))
            trial.create_dataset("lick_detected", data=np.array(lick, dtype=int))
            trial.create_dataset("lick_time", data=np.array(lwt, dtype=dt_str))
            trial.create_dataset("reward_delivered", data=np.array(deliv, dtype=int))

        # NEW: trial end reasons
        if trial_end_log:
            t_end, c_end, r_end = zip(*trial_end_log)
            trial = h5.require_group("trial")
            trial.create_dataset("end_t", data=np.array(t_end, dtype=dt_str))
            trial.create_dataset("end_counter", data=np.array(c_end))
            trial.create_dataset("end_reason", data=np.array(r_end, dtype=dt_str))

        # NEW: debug group for per-tick cmd/awaiting_step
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

    if arduino:
        arduino.close()

    print(f"[FINALIZE] Saved to {fp}")
