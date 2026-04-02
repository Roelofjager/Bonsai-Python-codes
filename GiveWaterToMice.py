# ============================================================
# Minimal Water Delivery Script
# No trial structure, no stage movement
# ============================================================

import time
import os
import h5py
from datetime import datetime
import numpy as np
import serial

# =========================
# USER SETTINGS
# =========================

PORT = "COM3"
BAUD = 115200

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "FREE_WATER_ONLY"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

# TTL settings
EXPECT_TTL = True
TTL_HIGH_THRESHOLD = 0.5
TTL_DEBOUNCE_SAMPLES = 3
SAVE_TTL_DATA = True

# Water settings
ENABLE_FREE_WATER = True
MAX_FREE_WATER_CALLS = 20

# Optional beam-clear-triggered water
USE_BEAM_CLEAR_TO_DISPENSE = False   # disabled by default
MIN_TIME_BETWEEN_DROPLETS_S  = 0.5

# =========================
# INTERNAL STATE
# =========================

serial_alive = False
arduino = None
RUN_ENABLED = False
start_pressed_time = None

free_water_call_count = 0
last_free_water_time_s = None
last_ttl_trigger_time_s = None
ttl_was_high = False

# Logs
cmd_log = []
ttl_data_log = []
ttl_time_log = []
event_log = []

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

# =========================
# STARTUP
# =========================

def startup():
    """
    Opens serial connection and resets all state.
    Call once when the script starts.
    """
    global arduino, serial_alive
    global RUN_ENABLED, start_pressed_time
    global free_water_call_count, last_free_water_time_s, last_ttl_trigger_time_s
    global ttl_was_high
    global cmd_log, ttl_data_log, ttl_time_log, event_log

    RUN_ENABLED = False
    start_pressed_time = None

    free_water_call_count = 0
    last_free_water_time_s = None
    last_ttl_trigger_time_s = None
    ttl_was_high = False

    cmd_log = []
    ttl_data_log = []
    ttl_time_log = []
    event_log = []

    try:
        arduino = serial.Serial(PORT, BAUD, timeout=0.2)
        time.sleep(2.0)
        arduino.reset_input_buffer()
        serial_alive = True

        t0 = time.time()
        while time.time() - t0 < 2.0:
            if arduino.in_waiting:
                print("[BOOT]", arduino.readline().decode(errors="ignore").strip())

        print(f"[STARTUP] Arduino connected on {PORT} at {BAUD} baud.")
        event_log.append((datetime.now().isoformat(timespec="milliseconds"), "SERIAL_CONNECTED"))
    except Exception as e:
        arduino = None
        serial_alive = False
        print("[STARTUP][ERROR]", e)
        event_log.append((datetime.now().isoformat(timespec="milliseconds"), f"SERIAL_ERROR:{e}"))

startup()

# =========================
# RUN CONTROL
# =========================

def start_run(_=None):
    """
    Enables water delivery and TTL processing.
    Call this from Bonsai Start if desired.
    """
    global RUN_ENABLED, start_pressed_time
    global free_water_call_count, last_free_water_time_s, last_ttl_trigger_time_s
    global ttl_was_high

    RUN_ENABLED = True
    start_pressed_time = datetime.now().isoformat(timespec="milliseconds")

    free_water_call_count = 0
    last_free_water_time_s = None
    last_ttl_trigger_time_s = None
    ttl_was_high = False

    print("[RUN] Start pressed. Water delivery enabled.")
    print(f"[RUN] Free water counter reset: 0/{MAX_FREE_WATER_CALLS}")
    event_log.append((datetime.now().isoformat(timespec="milliseconds"), "RUN_STARTED"))

# =========================
# WATER DELIVERY
# =========================

def can_give_water() -> bool:
    if not RUN_ENABLED:
        return False
    if not ENABLE_FREE_WATER:
        return False
    if free_water_call_count >= MAX_FREE_WATER_CALLS:
        return False
    return True

def give_water() -> bool:
    """
    Sends b'W' using safe_write.
    This is the function you can call manually or from a Bonsai timer.
    """
    global free_water_call_count, last_free_water_time_s

    ts = datetime.now().isoformat(timespec="milliseconds")

    if not can_give_water():
        if not RUN_ENABLED:
            reason = "RUN_NOT_ENABLED"
        elif not ENABLE_FREE_WATER:
            reason = "FREE_WATER_DISABLED"
        else:
            reason = "MAX_FREE_WATER_REACHED"

        print(f"[WATER] Blocked: {reason}")
        cmd_log.append((ts, reason))
        return False

    ok = safe_write(b"W")

    if ok:
        free_water_call_count += 1
        last_free_water_time_s = time.perf_counter()
        cmd_log.append((ts, f"W_{free_water_call_count}"))
        print(f"[WATER] Sent W ({free_water_call_count}/{MAX_FREE_WATER_CALLS})")
        return True
    else:
        cmd_log.append((ts, "W_FAIL"))
        print("[WATER] Failed to send W")
        return False

# Optional helper for Bonsai Timer node
def process_water_timer(_=None):
    give_water()
    return [0.0]

# =========================
# TTL PROCESSING
# =========================

def process_ttl(data):
    """
    Sensor logic in current setup:
    - 5 V = beam blocked
    - 0 V = beam clear

    We want to dispense water when the beam becomes clear again,
    so on a blocked -> clear transition.
    """
    global ttl_was_high, last_ttl_trigger_time_s

    if not EXPECT_TTL:
        raise RuntimeError("Received TTL data but EXPECT_TTL is False.")

    if data is None:
        return 0

    arr = np.asarray(data)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D TTL data array, got shape {arr.shape}")

    ts = datetime.now().isoformat(timespec="milliseconds")

    if SAVE_TTL_DATA:
        ttl_time_log.append(ts)
        ttl_data_log.append(arr.copy())

    # HIGH means beam blocked
    high_count = int(np.sum(arr >= TTL_HIGH_THRESHOLD))
    beam_blocked = (high_count >= TTL_DEBOUNCE_SAMPLES)

    # Detect blocked -> clear transition
    beam_cleared = (not beam_blocked) and ttl_was_high

    # Update previous state
    ttl_was_high = beam_blocked

    if not beam_cleared:
        return 0

    print("[TTL] Beam cleared")
    event_log.append((ts, "BEAM_CLEARED"))

    if USE_BEAM_CLEAR_TO_DISPENSE and RUN_ENABLED:
        now_s = time.perf_counter()
        allow_trigger = (
            last_ttl_trigger_time_s is None or
            (now_s - last_ttl_trigger_time_s) >= MIN_TIME_BETWEEN_DROPLETS_S 
        )

        if allow_trigger:
            ok = give_water()
            if ok:
                last_ttl_trigger_time_s = now_s
                return 1

    return 0

# =========================
# FINALIZE
# =========================

def finalize():
    """
    Saves logs and TTL data, then closes serial connection.
    """
    global arduino

    print("[FINALIZE] Saving data")
    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    dt_str = h5py.string_dtype("utf-8")

    with h5py.File(fp, "w") as h5:
        meta = h5.create_group("meta")
        meta.attrs["script"] = "MINIMAL_FREE_WATER_ONLY"
        meta.attrs["port"] = PORT
        meta.attrs["baud"] = BAUD
        meta.attrs["expect_ttl"] = EXPECT_TTL
        meta.attrs["ttl_high_threshold"] = TTL_HIGH_THRESHOLD
        meta.attrs["ttl_debounce_samples"] = TTL_DEBOUNCE_SAMPLES
        meta.attrs["save_ttl_data"] = SAVE_TTL_DATA
        meta.attrs["enable_free_water"] = ENABLE_FREE_WATER
        meta.attrs["max_free_water_calls"] = MAX_FREE_WATER_CALLS
        meta.attrs["use_beam_clear_to_dispense"] = USE_BEAM_CLEAR_TO_DISPENSE
        meta.attrs["min_time_between_droplets_s"] = MIN_TIME_BETWEEN_DROPLETS_S
        meta.attrs["free_water_call_count"] = free_water_call_count
        meta.attrs["run_enabled_at_finalize"] = RUN_ENABLED
        meta.attrs["start_pressed_time"] = start_pressed_time if start_pressed_time is not None else ""

        if cmd_log:
            t_cmd, cmd = zip(*cmd_log)
            h5.create_dataset("logs/cmd_t", data=np.array(t_cmd, dtype=dt_str))
            h5.create_dataset("logs/cmd", data=np.array(cmd, dtype=dt_str))

        if event_log:
            t_evt, evt = zip(*event_log)
            h5.create_dataset("logs/event_t", data=np.array(t_evt, dtype=dt_str))
            h5.create_dataset("logs/event", data=np.array(evt, dtype=dt_str))

        if SAVE_TTL_DATA and ttl_data_log:
            ttl = np.stack(ttl_data_log, axis=0)
            h5.create_dataset("bonsai/ttl_data", data=ttl)
            h5.create_dataset("bonsai/ttl_timestamps", data=np.array(ttl_time_log, dtype=dt_str))

    if arduino is not None:
        try:
            arduino.close()
            print("[FINALIZE] Serial connection closed")
        except Exception as e:
            print("[FINALIZE] Serial close error:", e)

    print(f"[FINALIZE] Saved to {fp}")