import os
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

BASE_PATH = Path(os.getenv("BONSAI_RECORDINGS_PATH", "./data/recordings"))
FILE_NAME = os.getenv("CAMERA_LOG_FILE_NAME", "camera_frame_logger_test.h5")
FILE = BASE_PATH / FILE_NAME

with h5py.File(str(FILE), "r") as h5:
    print("\n=== HDF5 STRUCTURE ===")
    def print_tree(name, obj):
        print(name)
    h5.visititems(print_tree)

    print("\n=== CAMERA DATA ===")

    frame_number = h5["camera/frame_number"][:]
    camera_timestamp = h5["camera/camera_timestamp"][:]
    t_perf = h5["camera/t_perf"][:]

# -----------------------
# Basic checks
# -----------------------

print("\n=== BASIC CHECKS ===")

print(f"Total frames: {len(frame_number)}")

# Check monotonic increase
diff_frames = np.diff(frame_number)
print(f"Frame increments unique values: {np.unique(diff_frames)}")

if np.all(diff_frames == 1):
    print("Frame numbers are sequential (GOOD)")
else:
    print("Frame numbers are NOT sequential (ISSUE)")

# -----------------------
# Timestamp checks
# -----------------------

diff_time = np.diff(t_perf)
fps_estimate = 1.0 / np.mean(diff_time)

print(f"\nEstimated FPS from t_perf: {fps_estimate:.2f}")

# -----------------------
# Plot timing
# -----------------------

plt.figure()
plt.plot(diff_time)
plt.title("Inter-frame time (perf_counter)")
plt.xlabel("Frame")
plt.ylabel("Δt (s)")

# -----------------------
# Camera timestamp check
# -----------------------

diff_cam_ts = np.diff(camera_timestamp)

print("\nCamera timestamp increments (unique):")
print(np.unique(diff_cam_ts)[:10])

print("\n=== DONE ===")
plt.show()
