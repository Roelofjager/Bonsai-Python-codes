# ============================================================
# Rotary Encoder Logging Script (NO MOTOR COMMANDS)
# ============================================================

import time
import os
import h5py
from datetime import datetime
import numpy as np

# =========================
# USER SETTINGS
# =========================

PORT = "COM3"
BAUD = 115200

BASE_PATH = r"C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof"
RECORDING_SPEC = "ROTARY_ENCODER"
FILE_NAME = f"recording_data_{RECORDING_SPEC}.h5"

# =========================
# INTERNAL STATE
# =========================

serial_alive = False
arduino = None

position_log = []     # (timestamp, position)
step_log = []         # (timestamp, direction, position)
mode_log = []         # (timestamp, mode)

current_position = None

# =========================
# SERIAL SETUP
# =========================

try:
    import serial
    arduino = serial.Serial(PORT, baudrate=BAUD, timeout=0.1)
    time.sleep(2)
    arduino.write(b"R\n")   # encoder mode
    serial_alive = True
    print("[SERIAL] Connected and set to ROTARY ENCODER mode")
except Exception as e:
    print("[SERIAL][ERROR]", e)
    arduino = None

# =========================
# SERIAL READ LOOP
# =========================

def process_data(data=None):
    """
    Called by Bonsai.
    data is ignored or logged raw if you want.
    """
    global current_position

    if not serial_alive or arduino is None:
        return [0.0]

    try:
        while arduino.in_waiting > 0:
            line = arduino.readline().decode(errors="ignore").strip()
            print(f"[SERIAL] {line}")
            ts = datetime.now().isoformat(timespec="milliseconds")

            # -------------------------
            # MODE CONFIRMATION
            # -------------------------
            if line.startswith("MODE:"):
                mode = line.split(":", 1)[1]
                mode_log.append((ts, mode))
                print(f"[MODE] {mode}")

            # -------------------------
            # POSITION UPDATE
            # -------------------------
            elif line.startswith("POS:"):
                try:
                    pos = int(line.split(":", 1)[1])
                    current_position = pos
                    position_log.append((ts, pos))
                except ValueError:
                    pass

            # -------------------------
            # STEP EVENT
            # -------------------------
            elif line.startswith("STEP:"):
                # Expected: STEP:+1 POS:17 SRC:ENC
                parts = line.split()
                direction = int(parts[0].split(":")[1])
                pos = None

                for p in parts:
                    if p.startswith("POS:"):
                        pos = int(p.split(":")[1])

                # Log STEP event
                step_log.append((ts, direction, pos))

                # ALSO log position here (this is the crucial fix)
                position_log.append((ts, pos))

                current_position = pos


            # -------------------------
            # IGNORE EVERYTHING ELSE
            # -------------------------
            else:
                pass

    except Exception:
        pass

    # Bonsai expects a return
    return [0.0]

# =========================
# FINALIZE
# =========================

def finalize():
    print("[FINALIZE] Saving rotary encoder data")

    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(fp, "w") as h5:
        meta = h5.create_group("meta")
        meta.attrs["control_mode"] = "ROTARY_ENCODER"

        grp_motor = h5.create_group("motor")

        # --- Position log ---
        if position_log:
            times, positions = zip(*position_log)
            grp_motor.create_dataset(
                "position_timestamps",
                data=np.array(times, dtype=dt)
            )
            grp_motor.create_dataset(
                "position_steps",
                data=np.array(positions, dtype=int)
            )

        # --- Step events ---
        if step_log:
            ts, direction, pos = zip(*step_log)
            grp_motor.create_dataset(
                "step_timestamps",
                data=np.array(ts, dtype=dt)
            )
            grp_motor.create_dataset(
                "step_direction",
                data=np.array(direction, dtype=int)
            )
            grp_motor.create_dataset(
                "step_position",
                data=np.array(pos, dtype=int)
            )

        # --- Mode log ---
        if mode_log:
            ts, modes = zip(*mode_log)
            h5.create_dataset(
                "mode_log_timestamps",
                data=np.array(ts, dtype=dt)
            )
            h5.create_dataset(
                "mode_log_values",
                data=np.array(modes, dtype=dt)
            )

    if arduino is not None:
        try:
            arduino.close()
        except Exception:
            pass

    print(f"[FINALIZE] Saved to {fp}")

