import os
import time
import h5py
import numpy as np
from datetime import datetime
from pathlib import Path

BASE_PATH = Path(os.getenv("BONSAI_RECORDINGS_PATH", "./data/recordings"))
FILE_NAME = os.getenv("CAMERA_LOG_FILE_NAME", "camera_frame_logger_test.h5")

camera_frame_log = []


def process_camera_frame(data=None):
    if data is None:
        return 0

    frame_number = int(data.Item1)
    camera_timestamp = int(data.Item2)

    ts_wall = datetime.now().isoformat(timespec="milliseconds")
    ts_perf = time.perf_counter()

    camera_frame_log.append(
        (frame_number, camera_timestamp, ts_wall, ts_perf)
    )

    return frame_number


def finalize():
    print("[FINALIZE] Saving camera frame log")

    os.makedirs(BASE_PATH, exist_ok=True)
    fp = BASE_PATH / FILE_NAME

    dt_str = h5py.string_dtype("utf-8")

    with h5py.File(str(fp), "w") as h5:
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