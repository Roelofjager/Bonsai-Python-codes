import numpy as np
import csv
import os
import h5py

# === USER CONFIGURATION ===
base_path = r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai\Spike detection BPT\Results"
csv_waveform_path = os.path.join(base_path, "raw_waveforms.csv")
csv_spikes_path = os.path.join(base_path, "spike_times.csv")
hdf5_out_path = os.path.join(base_path, "recording_data_converted.h5")

SAMPLE_RATE = 20000         # Hz (adjust to your original recording rate)
SAMPLES_PER_BUFFER = 1024   # adjust if known
SELECTED_CHANNELS = [0] # hardware channel numbers corresponding to data
THRESH_STD = 2.0
NOISE_SMOOTHING = 0.1
REFRACTORY_MS = 1.0

# === LOAD CSV DATA ===
print("Loading raw waveform CSV ...")
waveform_data = {}
with open(csv_waveform_path, "r") as f:
    reader = csv.reader(f)
    next(reader)  # skip header
    for row in reader:
        if len(row) < 3:
            continue
        buf_idx = int(row[0])
        ch_idx = int(row[1])
        values = np.array([float(v) for v in row[2].split(";") if v.strip()], dtype=float)
        waveform_data.setdefault(buf_idx, {})[ch_idx] = values

print("Loading spike times CSV ...")
spike_data = {}
with open(csv_spikes_path, "r") as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        if len(row) < 3:
            continue
        buf_idx = int(row[0])
        ch_idx = int(row[1])
        times = [float(v) for v in row[2].split(";") if v.strip()]
        spike_data.setdefault(buf_idx, {})[ch_idx] = np.array(times, dtype=float)

# === BUILD HDF5 STRUCTURE ===
print(f"Converting to HDF5: {hdf5_out_path}")
with h5py.File(hdf5_out_path, "w") as h5f:
    # --- Metadata ---
    meta = h5f.create_group("meta")
    meta.attrs["sample_rate"] = SAMPLE_RATE
    meta.attrs["samples_per_buffer"] = SAMPLES_PER_BUFFER
    meta.attrs["selected_hardware_channels"] = SELECTED_CHANNELS
    meta.attrs["threshold_std"] = THRESH_STD
    meta.attrs["noise_smoothing"] = NOISE_SMOOTHING
    meta.attrs["refractory_ms"] = REFRACTORY_MS
    meta.attrs["num_channels_stored"] = len(SELECTED_CHANNELS)

    # --- Raw waveforms ---
    grp_raw = h5f.create_group("raw_waveforms")
    for buf_idx, ch_dict in waveform_data.items():
        buf_channels = []
        for local_idx, hw_ch in enumerate(SELECTED_CHANNELS):
            if local_idx in ch_dict:
                trace = ch_dict[local_idx]
            elif hw_ch - 1 in ch_dict:  # compatibility fallback
                trace = ch_dict[hw_ch - 1]
            else:
                raise ValueError(f"No waveform data for buffer {buf_idx}, channel {hw_ch}")
            buf_channels.append(trace)
        data = np.stack(buf_channels)  # (num_selected_channels, samples)
        grp_raw.create_dataset(f"buffer_{buf_idx}", data=data, compression="gzip")

    # --- Spike times ---
    grp_spikes = h5f.create_group("spike_times")
    for buf_idx, ch_dict in spike_data.items():
        buf_grp = grp_spikes.create_group(f"buffer_{buf_idx}")
        for local_idx, hw_ch in enumerate(SELECTED_CHANNELS):
            spikes = []
            if local_idx in ch_dict:
                spikes = ch_dict[local_idx]
            elif hw_ch - 1 in ch_dict:
                spikes = ch_dict[hw_ch - 1]
            buf_grp.create_dataset(f"ch_{hw_ch}", data=np.array(spikes), compression="gzip")

print("✅ Conversion complete — new HDF5 file created successfully.")
print(f"Saved as: {hdf5_out_path}")
