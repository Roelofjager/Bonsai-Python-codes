import os
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import iirnotch, filtfilt

# ============================================================
# USER SETTINGS
# ============================================================
OPEN_EPHYS_RECORDING_DIR = Path(
    os.getenv(
        "OPEN_EPHYS_RECORDING_DIR",
        "./data/open_ephys/example_recording"
    )
)

folder = Path(
    os.getenv(
        "OPEN_EPHYS_CONTINUOUS_DIR",
        OPEN_EPHYS_RECORDING_DIR / "continuous" / "Acquisition_Board-100.acquisition_board"
    )
)

oebin_path = Path(
    os.getenv(
        "OPEN_EPHYS_OEBIN_PATH",
        OPEN_EPHYS_RECORDING_DIR / "structure.oebin"
    )
)

start_time_s = 0.0
duration_s = 5.0

ephys_channels_to_plot = [25]     # one-based ephys channel numbers for display
adc_channels_to_plot = []        # set to [] if you do not want ADC plots

downsample = 10

# FFT / spectrum settings
fft_channel = 0
fft_channels_average = [0, 1, 2, 3]
max_freq_to_plot = 500

# Notch filter settings
apply_notch = True
line_freq = 50                   # mains frequency in Europe
max_harmonic_freq = 500          # remove 50, 100, 150, ... up to this frequency
notch_q = 30                     # higher = narrower notch

# ============================================================
# FILTER FUNCTIONS
# ============================================================

def apply_notch_filter(signal, fs, freq, Q=30):
    """
    Apply a notch filter at one frequency.
    """
    b, a = iirnotch(freq, Q, fs)
    return filtfilt(b, a, signal)

def remove_line_noise(signal, fs, base_freq=50, max_freq=500, Q=30):
    """
    Remove line noise at base_freq and its harmonics up to max_freq.
    """
    filtered = signal.astype(np.float64).copy()

    harmonics = np.arange(base_freq, max_freq + base_freq, base_freq)
    for f in harmonics:
        if f >= fs / 2:
            break
        filtered = apply_notch_filter(filtered, fs, f, Q=Q)

    return filtered

def compute_amplitude_spectrum(signal, fs):
    """
    Compute one-sided amplitude spectrum.
    """
    signal = signal - np.mean(signal)
    n = len(signal)
    freqs = np.fft.rfftfreq(n, d=1 / fs)
    fft_vals = np.fft.rfft(signal)

    amplitude = np.abs(fft_vals) / n
    if len(amplitude) > 2:
        amplitude[1:-1] *= 2

    return freqs, amplitude

def compute_power_spectrum_db(signal, fs):
    """
    Compute one-sided power spectrum in dB.
    """
    signal = signal - np.mean(signal)
    n = len(signal)
    freqs = np.fft.rfftfreq(n, d=1 / fs)
    fft_vals = np.fft.rfft(signal)

    power = np.abs(fft_vals) ** 2 / n
    power_db = 10 * np.log10(power + 1e-12)

    return freqs, power_db

# ============================================================
# LOAD METADATA
# ============================================================

with open(oebin_path, "r") as f:
    meta = json.load(f)

cont = meta["continuous"][0]
sample_rate = cont["sample_rate"]
num_channels = cont["num_channels"]
channels_meta = cont["channels"]

channel_names = [ch["channel_name"] for ch in channels_meta]
channel_units = [ch["units"] for ch in channels_meta]
channel_bitvolts = [ch["bit_volts"] for ch in channels_meta]
channel_identifiers = [ch["identifier"] for ch in channels_meta]

# Separate ephys and ADC channels
ephys_idx = [i for i, ch in enumerate(channels_meta) if "ephys" in ch["identifier"]]
adc_idx = [i for i, ch in enumerate(channels_meta) if "adc" in ch["identifier"]]

print("=== METADATA SUMMARY ===")
print(f"Sample rate: {sample_rate} Hz")
print(f"Total channels: {num_channels}")
print(f"Ephys channels: {len(ephys_idx)}")
print(f"ADC channels: {len(adc_idx)}")
print(f"First ephys channel: {channel_names[ephys_idx[0]]}")
print(f"First ADC channel: {channel_names[adc_idx[0]]}")

# ============================================================
# LOAD ARRAYS
# ============================================================

dat_path = folder / "continuous.dat"
sample_numbers_path = folder / "sample_numbers.npy"
timestamps_path = folder / "timestamps.npy"

sample_numbers = np.load(sample_numbers_path)
timestamps = np.load(timestamps_path)

n_samples = len(timestamps)

print("\n=== RECORDING SUMMARY ===")
print(f"Loaded {n_samples} timestamps")
print(f"First timestamp: {timestamps[0]}")
print(f"Last timestamp: {timestamps[-1]}")
print(f"Recording duration: {timestamps[-1] - timestamps[0]:.3f} s")

if len(sample_numbers) != n_samples:
    raise ValueError("sample_numbers.npy and timestamps.npy do not match in length")

# ============================================================
# MEMORY MAP RAW DATA
# ============================================================

file_size_bytes = dat_path.stat().st_size
n_int16_values = file_size_bytes // np.dtype(np.int16).itemsize
expected_values = n_samples * num_channels

print(f"\ncontinuous.dat size: {file_size_bytes} bytes")
print(f"Expected int16 values: {expected_values}")
print(f"Found int16 values:    {n_int16_values}")

if n_int16_values != expected_values:
    raise ValueError("continuous.dat size does not match timestamps * num_channels")

data = np.memmap(
    dat_path,
    dtype=np.int16,
    mode="r",
    shape=(n_samples, num_channels)
)

print(f"Data shape: {data.shape}")

# ============================================================
# SELECT TIME WINDOW
# ============================================================

relative_time = timestamps - timestamps[0]

start_idx = np.searchsorted(relative_time, start_time_s)
end_idx = np.searchsorted(relative_time, start_time_s + duration_s)

print(f"\nRequested window: {start_time_s:.3f} to {start_time_s + duration_s:.3f} s")
print(f"Index window: {start_idx} to {end_idx}")

if end_idx <= start_idx:
    raise ValueError(
        f"Chosen time window is empty. Available range: 0 to {relative_time[-1]:.3f} s"
    )

time_window = relative_time[start_idx:end_idx]
data_window = data[start_idx:end_idx, :]

# ============================================================
# SCALE DATA
# ============================================================

bit_volts = np.array(channel_bitvolts, dtype=np.float32)
scaled_window = data_window.astype(np.float32) * bit_volts[np.newaxis, :]

# Extract ephys and ADC
ephys_data = scaled_window[:, ephys_idx]   # in uV
adc_data = scaled_window[:, adc_idx]       # in V

ephys_names = [channel_names[i] for i in ephys_idx]
adc_names = [channel_names[i] for i in adc_idx]

# ============================================================
# OPTIONAL: FILTER ONE OR MORE EPHYS CHANNELS WHEN NEEDED
# ============================================================

if fft_channel >= ephys_data.shape[1]:
    raise ValueError("fft_channel is out of range")

raw_signal = ephys_data[:, fft_channel]

if apply_notch:
    filtered_signal = remove_line_noise(
        raw_signal,
        fs=sample_rate,
        base_freq=line_freq,
        max_freq=max_harmonic_freq,
        Q=notch_q
    )
else:
    filtered_signal = raw_signal.copy()

# ============================================================
# PLOT EPHYS CHANNELS
# ============================================================

plt.figure(figsize=(12, 6))
correct_ephys = [ch - 1 for ch in ephys_channels_to_plot if 0 <= ch < ephys_data.shape[1]] # for display (1-based)

for ch in correct_ephys:
    if ch >= ephys_data.shape[1]:
        print(f"Skipping ephys channel index {ch}: out of range")
        continue

    plt.plot(
        time_window[::downsample],
        ephys_data[::downsample, ch],
        label=ephys_names[ch]
    )

plt.xlabel("Time since recording start (s)")
plt.ylabel("Amplitude (uV)")
plt.title("Ephys channels")
plt.legend()
plt.tight_layout()
# plt.show()

# ============================================================
# STACKED EPHYS VIEW
# ============================================================

valid_ephys = [ch for ch in ephys_channels_to_plot if ch < ephys_data.shape[1]]

if valid_ephys:
    plt.figure(figsize=(12, 8))

    offset_step = max(50, np.std(ephys_data[:, valid_ephys[0]]) * 5)

    for i, ch in enumerate(valid_ephys):
        trace = ephys_data[::downsample, ch]
        plt.plot(
            time_window[::downsample],
            trace + i * offset_step,
            label=ephys_names[ch]
        )

    plt.xlabel("Time since recording start (s)")
    plt.ylabel("Amplitude (uV) + offset")
    plt.title("Stacked ephys view")
    plt.legend()
    plt.tight_layout()
    # # plt.show()

# ============================================================
# PLOT ADC CHANNELS
# ============================================================

# if adc_channels_to_plot:
#     plt.figure(figsize=(12, 6))

#     for ch in adc_channels_to_plot:
#         if ch >= adc_data.shape[1]:
#             print(f"Skipping ADC channel index {ch}: out of range")
#             continue

#         plt.plot(
#             time_window[::downsample],
#             adc_data[::downsample, ch],
#             label=adc_names[ch]
#         )

#     plt.xlabel("Time since recording start (s)")
#     plt.ylabel("Amplitude (V)")
#     plt.title("ADC channels")
#     plt.legend()
#     plt.tight_layout()
    # plt.show()

# ============================================================
# RAW VS FILTERED SIGNAL
# ============================================================

plt.figure(figsize=(12, 6))
plt.plot(time_window[::downsample], raw_signal[::downsample], label="Raw", alpha=0.7)
plt.plot(time_window[::downsample], filtered_signal[::downsample], label="Filtered", alpha=0.85)
plt.xlabel("Time since recording start (s)")
plt.ylabel("Amplitude (uV)")
plt.title(f"Raw vs filtered signal ({ephys_names[fft_channel]})")
plt.legend()
plt.tight_layout()
# plt.show()

# ============================================================
# RMS PER EPHYS CHANNEL
# ============================================================

ephys_rms = np.sqrt(np.mean(ephys_data**2, axis=0))

plt.figure(figsize=(12, 4))
plt.plot(np.arange(1, len(ephys_rms) + 1), ephys_rms)
plt.xlabel("Ephys channel number")
plt.ylabel("RMS (uV)")
plt.title("RMS per ephys channel")
plt.tight_layout()
# plt.show()

# ============================================================
# AMPLITUDE SPECTRUM: RAW
# ============================================================

freqs_raw_amp, amp_raw = compute_amplitude_spectrum(raw_signal, sample_rate)
mask_raw_amp = freqs_raw_amp <= max_freq_to_plot

plt.figure(figsize=(12, 5))
plt.plot(freqs_raw_amp[mask_raw_amp], amp_raw[mask_raw_amp], color="red")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude (uV)")
plt.title(f"Amplitude spectrum of raw {ephys_names[fft_channel]}")
plt.tight_layout()
# plt.show()

# ============================================================
# AMPLITUDE SPECTRUM: FILTERED
# ============================================================

freqs_filt_amp, amp_filt = compute_amplitude_spectrum(filtered_signal, sample_rate)
mask_filt_amp = freqs_filt_amp <= max_freq_to_plot

plt.figure(figsize=(12, 5))
plt.plot(freqs_filt_amp[mask_filt_amp], amp_filt[mask_filt_amp], color="red")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude (uV)")
plt.title(f"Amplitude spectrum of filtered {ephys_names[fft_channel]}")
plt.tight_layout()
# plt.show()

# ============================================================
# POWER SPECTRUM IN dB: RAW
# ============================================================

freqs_raw_db, power_raw_db = compute_power_spectrum_db(raw_signal, sample_rate)
mask_raw_db = freqs_raw_db <= max_freq_to_plot

plt.figure(figsize=(12, 5))
plt.plot(freqs_raw_db[mask_raw_db], power_raw_db[mask_raw_db], color="red")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (dB)")
plt.title(f"Power spectrum of raw {ephys_names[fft_channel]}")
plt.tight_layout()
# plt.show()

# ============================================================
# POWER SPECTRUM IN dB: FILTERED
# ============================================================

freqs_filt_db, power_filt_db = compute_power_spectrum_db(filtered_signal, sample_rate)
mask_filt_db = freqs_filt_db <= max_freq_to_plot

plt.figure(figsize=(12, 5))
plt.plot(freqs_filt_db[mask_filt_db], power_filt_db[mask_filt_db], color="red")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (dB)")
plt.title(f"Power spectrum of filtered {ephys_names[fft_channel]}")
plt.tight_layout()
# plt.show()

# ============================================================
# AVERAGE POWER SPECTRUM ACROSS SELECTED CHANNELS
# RAW AND FILTERED
# ============================================================

all_power_raw = []
all_power_filt = []
freqs_avg = None

for ch in fft_channels_average:
    if ch >= ephys_data.shape[1]:
        print(f"Skipping FFT average channel {ch}: out of range")
        continue

    sig_raw = ephys_data[:, ch]

    if apply_notch:
        sig_filt = remove_line_noise(
            sig_raw,
            fs=sample_rate,
            base_freq=line_freq,
            max_freq=max_harmonic_freq,
            Q=notch_q
        )
    else:
        sig_filt = sig_raw.copy()

    freqs_here, p_raw_db = compute_power_spectrum_db(sig_raw, sample_rate)
    _, p_filt_db = compute_power_spectrum_db(sig_filt, sample_rate)

    # For averaging, average linear power first, not dB
    sig_raw_zero = sig_raw - np.mean(sig_raw)
    sig_filt_zero = sig_filt - np.mean(sig_filt)

    n = len(sig_raw_zero)
    freqs_avg = np.fft.rfftfreq(n, d=1 / sample_rate)

    fft_raw = np.fft.rfft(sig_raw_zero)
    fft_filt = np.fft.rfft(sig_filt_zero)

    power_raw = np.abs(fft_raw) ** 2 / n
    power_filt = np.abs(fft_filt) ** 2 / n

    all_power_raw.append(power_raw)
    all_power_filt.append(power_filt)

if len(all_power_raw) > 0:
    mean_power_raw = np.mean(np.vstack(all_power_raw), axis=0)
    mean_power_filt = np.mean(np.vstack(all_power_filt), axis=0)

    mean_power_raw_db = 10 * np.log10(mean_power_raw + 1e-12)
    mean_power_filt_db = 10 * np.log10(mean_power_filt + 1e-12)

    mask_avg = freqs_avg <= max_freq_to_plot

    plt.figure(figsize=(12, 5))
    plt.plot(freqs_avg[mask_avg], mean_power_raw_db[mask_avg], color="red")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Mean power (dB)")
    plt.title("Average raw power spectrum across selected ephys channels")
    plt.tight_layout()
    # plt.show()

    plt.figure(figsize=(12, 5))
    plt.plot(freqs_avg[mask_avg], mean_power_filt_db[mask_avg], color="red")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Mean power (dB)")
    plt.title("Average filtered power spectrum across selected ephys channels")
    plt.tight_layout()
    # plt.show()

print("\nDone.")
# ============================================================
# ESCAPE HANDLER
# ============================================================

def on_key(event):
    if event.key == "escape":
        plt.close("all")

for fig_num in plt.get_fignums():
    plt.figure(fig_num).canvas.mpl_connect("key_press_event", on_key)

plt.show()