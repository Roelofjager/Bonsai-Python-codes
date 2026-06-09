import os
import time
import h5py
import numpy as np
from datetime import datetime
from pathlib import Path

BASE_PATH = Path(os.getenv("BONSAI_RECORDINGS_PATH", "./data/recordings"))
FILE_NAME = "camera_frame_logger_test.h5"

camera_frame_log = []


def process_camera_frame(data=None):
    """
    Test version: inspect what Bonsai sends from Zip.
    """
    if data is None:
        print("[CAMERA] Received None")
        return 0

    print("[CAMERA] type:", type(data))
    print("[CAMERA] value:", data)

    try:
        frame_number, camera_timestamp = data
    except Exception as e:
        print("[CAMERA][ERROR] Could not unpack data:", e)
        return 0

    ts_wall = datetime.now().isoformat(timespec="milliseconds")
    ts_perf = time.perf_counter()

    camera_frame_log.append(
        (int(frame_number), int(camera_timestamp), ts_wall, ts_perf)
    )

    return int(frame_number)


def finalize():
    print("[FINALIZE] Saving camera frame log")

    os.makedirs(BASE_PATH, exist_ok=True)
    fp = os.path.join(BASE_PATH, FILE_NAME)

    dt_str = h5py.string_dtype("utf-8")

    with h5py.File(fp, "w") as h5:
        meta = h5.create_group("meta")
        meta.attrs["created_at"] = datetime.now().isoformat(timespec="milliseconds")
        meta.attrs["description"] = "Camera frame timestamp logging test"

        if camera_frame_log:
            frame_number, camera_timestamp, t_wall, t_perf = zip(*camera_frame_log)

            cam = h5.create_group("camera")
            cam.create_dataset("frame_number", data=np.array(frame_number, dtype=int))
            cam.create_dataset("camera_timestamp", data=np.array(camera_timestamp, dtype=np.int64))
            cam.create_dataset("t_wall", data=np.array(t_wall, dtype=dt_str))
            cam.create_dataset("t_perf", data=np.array(t_perf))

    print(f"[FINALIZE] Saved {len(camera_frame_log)} frames to {fp}")