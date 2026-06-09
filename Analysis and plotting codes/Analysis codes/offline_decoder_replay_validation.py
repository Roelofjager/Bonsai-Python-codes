import os
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

# ============================================================
# USER SETTINGS
# ============================================================
DATA_DIR = Path(os.getenv("LA_RESULTS_PATH", "./data/la_results"))
RUNTIME_TABLE_DIR = Path(os.getenv("RUNTIME_TABLE_DIR", DATA_DIR / "runtime_tables"))

RECORDING_FILE = os.getenv("REPLAY_H5_FILE", "example_recording.h5")
RUNTIME_CSV_FILE = os.getenv("REPLAY_RUNTIME_CSV", "example_runtime_table.csv")

H5_PATH = DATA_DIR / RECORDING_FILE
RUNTIME_CSV = RUNTIME_TABLE_DIR / RUNTIME_CSV_FILE

OUTPUT_DIR = Path(
    os.getenv(
        "OFFLINE_REPLAY_OUTPUT_DIR",
        RUNTIME_TABLE_DIR / "offline_decoder_replay"
    )
)

OUTPUT_BASENAME = os.getenv(
    "OFFLINE_REPLAY_OUTPUT_BASENAME",
    "offline_decoder_replay_example_recording"
)

# ============================================================
# DECODER SETTINGS FROM RECORDING SCRIPT
# Do not change these unless the original recording script changed.
# ============================================================

CALIB_STEPS = 100
RECAL_WINDOW = 50
RECAL_INTERVAL = 20
DELTA_SD = 1.5

EMA_ALPHA = 0.25

THRESH_STD = 5.0
REFRACTORY_MS = 1.0
NOISE_SMOOTHING = 0.1


# ============================================================
# BASIC HELPERS
# ============================================================

def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def h5_exists(h5, path):
    return path in h5


def load_h5_data(h5_path):
    with h5py.File(h5_path, "r") as h5:
        sample_rate = float(h5["meta"].attrs["sample_rate"])
        samples_per_buffer = int(h5["meta"].attrs["samples_per_buffer"])
        num_channels = int(h5["meta"].attrs["num_channels"])

        selected_channels = h5["meta"].attrs.get("selected_channels", None)
        if selected_channels is not None:
            selected_channels = np.array(selected_channels).astype(int).tolist()

        raw_buffers = h5["neural/raw_buffers"][:].astype(np.float32)

        raw_timestamps = None
        if h5_exists(h5, "neural/raw_timestamps"):
            raw_timestamps = read_str_array(h5["neural/raw_timestamps"][:])

        online_spike_threshold = None
        if h5_exists(h5, "neural/spike_threshold"):
            online_spike_threshold = h5["neural/spike_threshold"][:].astype(float)

        online_spike_crossing_sample = np.array([], dtype=np.int64)
        online_spike_crossing_channel = np.array([], dtype=np.int64)

        if h5_exists(h5, "neural/spike_crossing_sample"):
            online_spike_crossing_sample = h5["neural/spike_crossing_sample"][:].astype(np.int64)

        if h5_exists(h5, "neural/spike_crossing_channel"):
            online_spike_crossing_channel = h5["neural/spike_crossing_channel"][:].astype(np.int64)

        online_ema_fr = None
        if h5_exists(h5, "firing_rate"):
            online_ema_fr = h5["firing_rate"][:].astype(float)

        online_thr_hi = None
        if h5_exists(h5, "thr_hi_hist"):
            online_thr_hi = h5["thr_hi_hist"][:].astype(float)

        online_thr_lo = None
        if h5_exists(h5, "thr_lo_hist"):
            online_thr_lo = h5["thr_lo_hist"][:].astype(float)

    # Canonicalize raw buffer shape to:
    # n_buffers x samples_per_buffer x num_channels
    if raw_buffers.ndim == 3:
        if raw_buffers.shape[1] == samples_per_buffer and raw_buffers.shape[2] == num_channels:
            pass
        elif raw_buffers.shape[1] == num_channels and raw_buffers.shape[2] == samples_per_buffer:
            raw_buffers = np.transpose(raw_buffers, (0, 2, 1)).copy()
        else:
            raise ValueError(
                f"Unexpected raw buffer shape: {raw_buffers.shape}. "
                f"Expected n_buffers x {samples_per_buffer} x {num_channels}."
            )
    elif raw_buffers.ndim == 2:
        expected_flat = samples_per_buffer * num_channels
        if raw_buffers.shape[1] != expected_flat:
            raise ValueError(
                f"Unexpected flat raw buffer shape: {raw_buffers.shape}. "
                f"Expected second dimension {expected_flat}."
            )

        # For this recording script, live input was channel-major before conversion.
        # However, the script saved canonical 3D buffers when SAVE_RAW_BUFFERS_AS_3D=True.
        # This branch is only a fallback for legacy files.
        raw_buffers = raw_buffers.reshape(
            raw_buffers.shape[0],
            num_channels,
            samples_per_buffer,
        )
        raw_buffers = np.transpose(raw_buffers, (0, 2, 1)).copy()
    else:
        raise ValueError(f"Unexpected raw buffer dimensions: {raw_buffers.ndim}")

    return {
        "sample_rate": sample_rate,
        "samples_per_buffer": samples_per_buffer,
        "num_channels": num_channels,
        "selected_channels": selected_channels,
        "raw_buffers": raw_buffers,
        "raw_timestamps": raw_timestamps,
        "online_spike_threshold": online_spike_threshold,
        "online_spike_crossing_sample": online_spike_crossing_sample,
        "online_spike_crossing_channel": online_spike_crossing_channel,
        "online_ema_fr": online_ema_fr,
        "online_thr_hi": online_thr_hi,
        "online_thr_lo": online_thr_lo,
    }


def differentiate_signal(trace):
    trace = np.asarray(trace, dtype=np.float32)
    return np.diff(trace, prepend=trace[0])


def detect_spikes_exact_online_style(trace_diff, ch_idx, running_std, sample_rate):
    """
    Exact replication of the online detector.

    Online code:
        crossings = np.where(
            (trace_diff[:-1] > thr) & (trace_diff[1:] <= thr)
        )[0]

    This returns index c, where:
        trace_diff[c] > threshold
        trace_diff[c + 1] <= threshold

    Therefore:
        stored crossing index = c
        actual threshold-crossing sample = c + 1
    """

    std_now = float(np.std(trace_diff))

    if running_std[ch_idx] == 0.0:
        running_std[ch_idx] = std_now
    else:
        running_std[ch_idx] = (
            (1.0 - NOISE_SMOOTHING) * running_std[ch_idx]
            + NOISE_SMOOTHING * std_now
        )

    thr = -THRESH_STD * running_std[ch_idx]

    crossings = np.where(
        (trace_diff[:-1] > thr) & (trace_diff[1:] <= thr)
    )[0]

    if crossings.size == 0:
        return thr, np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    refractory = int(REFRACTORY_MS * sample_rate / 1000.0)

    valid = [int(crossings[0])]
    for c in crossings[1:]:
        c = int(c)
        if c - valid[-1] > refractory:
            valid.append(c)

    stored_indices = np.array(valid, dtype=np.int64)
    actual_crossing_indices = stored_indices + 1

    return thr, stored_indices, actual_crossing_indices


def decoder_from_features(ema_fr, thr_hi, thr_lo):
    """
    Exact two-channel opponent decoder from the recording script.

    Channel 0:
        high firing -> +1
        low firing  -> -1

    Channel 1:
        high firing -> -1
        low firing  -> +1

    Decision = mean(votes)
    """

    votes = []

    if len(ema_fr) >= 1:
        if ema_fr[0] >= thr_hi[0]:
            votes.append(1)
        elif ema_fr[0] <= thr_lo[0]:
            votes.append(-1)
        else:
            votes.append(0)

    if len(ema_fr) >= 2:
        if ema_fr[1] >= thr_hi[1]:
            votes.append(-1)
        elif ema_fr[1] <= thr_lo[1]:
            votes.append(1)
        else:
            votes.append(0)

    if len(votes) == 0:
        return 0.0

    return float(np.mean(votes))


def determine_processed_buffer_indices(online_spike_threshold, n_buffers):
    """
    The online script appends [NaN, NaN] to spike_thr_log for every saved raw buffer.
    It only fills this row when get_firing_rate() is actually called.

    Therefore, rows with finite spike thresholds are the raw buffers that were
    actually processed by the online neural pipeline.
    """

    if online_spike_threshold is None:
        raise ValueError(
            "Cannot determine processed buffers because /neural/spike_threshold is missing."
        )

    if online_spike_threshold.shape[0] != n_buffers:
        print("[WARNING] spike_threshold row count does not match raw buffer count.")
        print(f"          spike_threshold rows: {online_spike_threshold.shape[0]}")
        print(f"          raw buffers:          {n_buffers}")

    finite_any = np.isfinite(online_spike_threshold).any(axis=1)
    processed_idx = np.where(finite_any)[0].astype(np.int64)

    return processed_idx


# ============================================================
# OFFLINE REPLAY
# ============================================================

def replay_online_decoder(data):
    raw_buffers = data["raw_buffers"]
    sample_rate = data["sample_rate"]
    samples_per_buffer = data["samples_per_buffer"]
    num_channels = data["num_channels"]

    online_spike_threshold = data["online_spike_threshold"]

    n_buffers = raw_buffers.shape[0]
    buffer_duration_s = samples_per_buffer / sample_rate

    processed_buffer_idx = determine_processed_buffer_indices(
        online_spike_threshold=online_spike_threshold,
        n_buffers=n_buffers,
    )

    running_std = np.zeros(num_channels, dtype=float)
    ema_fr = np.zeros(num_channels, dtype=float)
    thr_hi = np.zeros(num_channels, dtype=float)
    thr_lo = np.zeros(num_channels, dtype=float)

    baseline_store = [[] for _ in range(num_channels)]
    rolling_buffer = [[] for _ in range(num_channels)]

    step_count = 0
    last_recal_step = 0

    replay_ema = []
    replay_thr_hi = []
    replay_thr_lo = []
    replay_fr_raw = []
    replay_spike_threshold = np.full((n_buffers, num_channels), np.nan, dtype=float)
    replay_decision = []

    replay_crossing_records = []
    replay_actual_crossing_records = []

    for b in processed_buffer_idx:
        step_count += 1

        fr_raw = np.zeros(num_channels, dtype=float)

        for ch in range(num_channels):
            trace = raw_buffers[b, :, ch]
            trace_diff = differentiate_signal(trace)

            thr, stored_crossings, actual_crossings = detect_spikes_exact_online_style(
                trace_diff=trace_diff,
                ch_idx=ch,
                running_std=running_std,
                sample_rate=sample_rate,
            )

            replay_spike_threshold[b, ch] = thr

            fr_raw[ch] = len(stored_crossings) / buffer_duration_s

            for local_sample in stored_crossings:
                global_sample = int(b * samples_per_buffer + local_sample)
                replay_crossing_records.append((global_sample, ch, b, int(local_sample)))

            for local_sample in actual_crossings:
                global_sample = int(b * samples_per_buffer + local_sample)
                replay_actual_crossing_records.append((global_sample, ch, b, int(local_sample)))

        if step_count == 1:
            ema_fr[:] = fr_raw
        else:
            ema_fr[:] = EMA_ALPHA * fr_raw + (1.0 - EMA_ALPHA) * ema_fr

        # Calibration phase
        if step_count <= CALIB_STEPS:
            for ch in range(num_channels):
                baseline_store[ch].append(float(ema_fr[ch]))

            if step_count == CALIB_STEPS:
                for ch in range(num_channels):
                    arr = np.array(baseline_store[ch], dtype=float)
                    med = np.median(arr)
                    mad = np.median(np.abs(arr - med))
                    sd = 1.4826 * mad
                    thr_hi[ch] = med + DELTA_SD * sd
                    thr_lo[ch] = med - DELTA_SD * sd

                last_recal_step = step_count

        # Active/recalibration phase
        else:
            for ch in range(num_channels):
                rolling_buffer[ch].append(float(ema_fr[ch]))
                if len(rolling_buffer[ch]) > RECAL_WINDOW:
                    rolling_buffer[ch].pop(0)

            if (step_count - last_recal_step) >= RECAL_INTERVAL:
                last_recal_step = step_count

                for ch in range(num_channels):
                    buf = np.array(rolling_buffer[ch], dtype=float)
                    if buf.size > 2:
                        med = np.median(buf)
                        mad = np.median(np.abs(buf - med))
                        sd = 1.4826 * mad
                        thr_hi[ch] = med + DELTA_SD * sd
                        thr_lo[ch] = med - DELTA_SD * sd

        decision = decoder_from_features(ema_fr, thr_hi, thr_lo)

        replay_fr_raw.append(fr_raw.copy())
        replay_ema.append(ema_fr.copy())
        replay_thr_hi.append(thr_hi.copy())
        replay_thr_lo.append(thr_lo.copy())
        replay_decision.append(decision)

    replay_crossings = pd.DataFrame(
        replay_crossing_records,
        columns=["global_sample_logged_style", "channel", "buffer_index", "local_sample_logged_style"],
    )

    replay_actual_crossings = pd.DataFrame(
        replay_actual_crossing_records,
        columns=["global_sample_actual_crossing", "channel", "buffer_index", "local_sample_actual_crossing"],
    )

    return {
        "processed_buffer_idx": processed_buffer_idx,
        "replay_fr_raw": np.array(replay_fr_raw, dtype=float),
        "replay_ema": np.array(replay_ema, dtype=float),
        "replay_thr_hi": np.array(replay_thr_hi, dtype=float),
        "replay_thr_lo": np.array(replay_thr_lo, dtype=float),
        "replay_spike_threshold": replay_spike_threshold,
        "replay_decision": np.array(replay_decision, dtype=float),
        "replay_crossings": replay_crossings,
        "replay_actual_crossings": replay_actual_crossings,
    }


# ============================================================
# COMPARISON HELPERS
# ============================================================

def compare_arrays(name, online, replay, atol=1e-9):
    if online is None:
        return {
            "name": name,
            "available": False,
            "n_online": np.nan,
            "n_replay": len(replay),
            "n_compared": 0,
            "n_exact_or_close": 0,
            "percent_match": np.nan,
            "max_abs_error": np.nan,
            "mean_abs_error": np.nan,
            "pearson_r": np.nan,
        }

    n = min(len(online), len(replay))
    online_c = np.asarray(online[:n], dtype=float)
    replay_c = np.asarray(replay[:n], dtype=float)

    finite = np.isfinite(online_c) & np.isfinite(replay_c)
    n_values = int(finite.sum())

    if n_values == 0:
        return {
            "name": name,
            "available": True,
            "n_online": len(online),
            "n_replay": len(replay),
            "n_compared": 0,
            "n_exact_or_close": 0,
            "percent_match": np.nan,
            "max_abs_error": np.nan,
            "mean_abs_error": np.nan,
            "pearson_r": np.nan,
        }

    abs_err = np.abs(online_c[finite] - replay_c[finite])
    close = np.isclose(online_c[finite], replay_c[finite], atol=atol, rtol=0)

    if n_values > 1 and np.std(online_c[finite]) > 0 and np.std(replay_c[finite]) > 0:
        pearson_r = float(np.corrcoef(online_c[finite], replay_c[finite])[0, 1])
    else:
        pearson_r = np.nan

    return {
        "name": name,
        "available": True,
        "n_online": len(online),
        "n_replay": len(replay),
        "n_compared": n_values,
        "n_exact_or_close": int(close.sum()),
        "percent_match": 100 * close.sum() / n_values,
        "max_abs_error": float(abs_err.max()),
        "mean_abs_error": float(abs_err.mean()),
        "pearson_r": pearson_r,
    }


def compare_spike_thresholds(data, replay):
    online = data["online_spike_threshold"]
    replay_thr = replay["replay_spike_threshold"]

    if online is None:
        return pd.DataFrame()

    rows = []
    num_channels = data["num_channels"]

    for ch in range(num_channels):
        finite = np.isfinite(online[:, ch]) & np.isfinite(replay_thr[:, ch])
        n = int(finite.sum())

        if n == 0:
            rows.append({
                "channel": ch,
                "n_compared_buffers": 0,
                "n_close": 0,
                "percent_match": np.nan,
                "max_abs_error": np.nan,
                "mean_abs_error": np.nan,
            })
            continue

        abs_err = np.abs(online[finite, ch] - replay_thr[finite, ch])
        close = np.isclose(online[finite, ch], replay_thr[finite, ch], atol=1e-9, rtol=0)

        rows.append({
            "channel": ch,
            "n_compared_buffers": n,
            "n_close": int(close.sum()),
            "percent_match": 100 * close.sum() / n,
            "max_abs_error": float(abs_err.max()),
            "mean_abs_error": float(abs_err.mean()),
        })

    return pd.DataFrame(rows)


def compare_crossing_samples(data, replay):
    online_samples = data["online_spike_crossing_sample"]
    online_channels = data["online_spike_crossing_channel"]

    replay_crossings = replay["replay_crossings"]
    replay_actual = replay["replay_actual_crossings"]

    rows = []

    for ch in range(data["num_channels"]):
        online_set = set(online_samples[online_channels == ch].astype(int).tolist())

        replay_logged_set = set(
            replay_crossings.loc[
                replay_crossings["channel"] == ch,
                "global_sample_logged_style"
            ].astype(int).tolist()
        )

        replay_actual_set = set(
            replay_actual.loc[
                replay_actual["channel"] == ch,
                "global_sample_actual_crossing"
            ].astype(int).tolist()
        )

        exact_intersection = online_set & replay_logged_set
        actual_intersection = online_set & replay_actual_set

        rows.append({
            "channel": ch,

            "n_online_logged_crossings": len(online_set),
            "n_replay_logged_style_crossings": len(replay_logged_set),
            "n_replay_actual_crossing_samples": len(replay_actual_set),

            "n_exact_logged_style_matches": len(exact_intersection),
            "percent_exact_logged_style_matches_vs_online": (
                100 * len(exact_intersection) / len(online_set)
                if len(online_set) else np.nan
            ),

            "n_matches_if_replay_uses_actual_crossing_sample_c_plus_1": len(actual_intersection),
            "percent_matches_if_replay_uses_actual_crossing_sample_c_plus_1": (
                100 * len(actual_intersection) / len(online_set)
                if len(online_set) else np.nan
            ),

            "n_online_missing_from_replay_logged_style": len(online_set - replay_logged_set),
            "n_replay_logged_style_extra_vs_online": len(replay_logged_set - online_set),
        })

    return pd.DataFrame(rows)


def compare_feature_histories(data, replay):
    rows = []

    rows.append(compare_arrays(
        name="EMA firing rate",
        online=data["online_ema_fr"],
        replay=replay["replay_ema"],
        atol=1e-9,
    ))

    rows.append(compare_arrays(
        name="High adaptive threshold",
        online=data["online_thr_hi"],
        replay=replay["replay_thr_hi"],
        atol=1e-9,
    ))

    rows.append(compare_arrays(
        name="Low adaptive threshold",
        online=data["online_thr_lo"],
        replay=replay["replay_thr_lo"],
        atol=1e-9,
    ))

    return pd.DataFrame(rows)


def compare_decoder_from_runtime(runtime_csv):
    runtime = pd.read_csv(runtime_csv)

    required = [
        "trial_state",
        "decision",
        "ema_fr_ch0",
        "ema_fr_ch1",
        "thr_hi_ch0",
        "thr_hi_ch1",
        "thr_lo_ch0",
        "thr_lo_ch1",
    ]

    missing = [c for c in required if c not in runtime.columns]
    if missing:
        raise ValueError(
            f"Runtime table missing required columns for decoder comparison: {missing}"
        )

    for c in required:
        if c != "trial_state":
            runtime[c] = pd.to_numeric(runtime[c], errors="coerce")

    runtime["trial_state"] = runtime["trial_state"].astype(str)

    valid = (
        runtime["decision"].notna()
        & runtime["ema_fr_ch0"].notna()
        & runtime["ema_fr_ch1"].notna()
        & runtime["thr_hi_ch0"].notna()
        & runtime["thr_hi_ch1"].notna()
        & runtime["thr_lo_ch0"].notna()
        & runtime["thr_lo_ch1"].notna()
    )

    # Thresholds are zero during initial calibration and should not be used
    # for active decoder comparison.
    valid = valid & (
        runtime[["thr_hi_ch0", "thr_hi_ch1", "thr_lo_ch0", "thr_lo_ch1"]]
        .abs()
        .sum(axis=1) > 0
    )

    runtime_valid = runtime[valid].copy()

    recomputed = []
    for _, row in runtime_valid.iterrows():
        ema = np.array([row["ema_fr_ch0"], row["ema_fr_ch1"]], dtype=float)
        hi = np.array([row["thr_hi_ch0"], row["thr_hi_ch1"]], dtype=float)
        lo = np.array([row["thr_lo_ch0"], row["thr_lo_ch1"]], dtype=float)
        recomputed.append(decoder_from_features(ema, hi, lo))

    runtime_valid["decision_recomputed_from_logged_features"] = recomputed
    runtime_valid["decision_match"] = np.isclose(
        runtime_valid["decision"],
        runtime_valid["decision_recomputed_from_logged_features"],
        atol=1e-9,
        rtol=0,
    )

    all_valid = runtime_valid
    active_valid = runtime_valid[runtime_valid["trial_state"] == "ACTIVE"].copy()

    summary_rows = []

    for name, df in [
        ("all_valid_runtime_samples", all_valid),
        ("active_runtime_samples", active_valid),
    ]:
        n = len(df)
        n_match = int(df["decision_match"].sum()) if n else 0

        summary_rows.append({
            "comparison": name,
            "n_samples": n,
            "n_matches": n_match,
            "n_mismatches": n - n_match,
            "percent_decoder_agreement": 100 * n_match / n if n else np.nan,
            "n_logged_negative": int((df["decision"] < 0).sum()) if n else 0,
            "n_logged_zero": int((df["decision"] == 0).sum()) if n else 0,
            "n_logged_positive": int((df["decision"] > 0).sum()) if n else 0,
            "n_recomputed_negative": int((df["decision_recomputed_from_logged_features"] < 0).sum()) if n else 0,
            "n_recomputed_zero": int((df["decision_recomputed_from_logged_features"] == 0).sum()) if n else 0,
            "n_recomputed_positive": int((df["decision_recomputed_from_logged_features"] > 0).sum()) if n else 0,
        })

    mismatch_table = runtime_valid[~runtime_valid["decision_match"]].copy()

    return pd.DataFrame(summary_rows), runtime_valid, mismatch_table


def compare_replay_decision_to_logged_feature_decision(data, replay):
    """
    Compares offline replay decision to decision computed from the online-saved
    feature arrays in the HDF5 file.

    This avoids guessing trial state from timestamps. It tests whether raw-buffer
    replay reproduces the feature-level decoder input and therefore the same
    decoder decision.
    """

    online_ema = data["online_ema_fr"]
    online_hi = data["online_thr_hi"]
    online_lo = data["online_thr_lo"]

    if online_ema is None or online_hi is None or online_lo is None:
        return pd.DataFrame([{
            "comparison": "replay_decision_vs_h5_feature_decision",
            "n_samples": 0,
            "n_matches": 0,
            "n_mismatches": 0,
            "percent_decoder_agreement": np.nan,
        }])

    n = min(
        len(online_ema),
        len(online_hi),
        len(online_lo),
        len(replay["replay_decision"]),
    )

    online_feature_decision = np.array([
        decoder_from_features(online_ema[i], online_hi[i], online_lo[i])
        for i in range(n)
    ], dtype=float)

    replay_decision = replay["replay_decision"][:n]

    # Ignore calibration samples where all thresholds are still zero.
    valid = np.sum(np.abs(online_hi[:n]) + np.abs(online_lo[:n]), axis=1) > 0

    online_valid = online_feature_decision[valid]
    replay_valid = replay_decision[valid]

    match = np.isclose(online_valid, replay_valid, atol=1e-9, rtol=0)

    return pd.DataFrame([{
        "comparison": "replay_decision_vs_h5_feature_decision",
        "n_samples": int(len(match)),
        "n_matches": int(match.sum()),
        "n_mismatches": int((~match).sum()),
        "percent_decoder_agreement": (
            100 * match.sum() / len(match)
            if len(match) else np.nan
        ),
        "n_online_feature_negative": int((online_valid < 0).sum()),
        "n_online_feature_zero": int((online_valid == 0).sum()),
        "n_online_feature_positive": int((online_valid > 0).sum()),
        "n_replay_negative": int((replay_valid < 0).sum()),
        "n_replay_zero": int((replay_valid == 0).sum()),
        "n_replay_positive": int((replay_valid > 0).sum()),
    }])


# ============================================================
# PRINTING AND SAVING
# ============================================================

def print_summary(data, replay, feature_cmp, spike_thr_cmp, crossing_cmp,
                  runtime_decision_summary, replay_decision_summary):
    selected = data["selected_channels"]
    selected_text = ",".join(map(str, selected)) if selected is not None else "not available"

    print("\n================ OFFLINE DECODER REPLAY SUMMARY ================\n")

    print("Recording metadata")
    print(f"  Selected hardware channels: {selected_text}")
    print(f"  Saved channels: {data['num_channels']}")
    print(f"  Sampling rate: {data['sample_rate']:.0f} Hz")
    print(f"  Samples per buffer: {data['samples_per_buffer']}")
    print(f"  Raw buffers saved: {data['raw_buffers'].shape[0]}")
    print(f"  Buffers replayed through decoder: {len(replay['processed_buffer_idx'])}")

    print("\nFeature replay compared with HDF5 online logs")
    for _, row in feature_cmp.iterrows():
        print(
            f"  {row['name']}: "
            f"{row['n_exact_or_close']} / {row['n_compared']} values matched "
            f"({row['percent_match']:.2f}%), "
            f"max abs. error = {row['max_abs_error']:.6g}, "
            f"mean abs. error = {row['mean_abs_error']:.6g}"
        )

    print("\nSpike-threshold replay compared with HDF5 online logs")
    for _, row in spike_thr_cmp.iterrows():
        ch = int(row["channel"])
        hw = selected[ch] if selected is not None and ch < len(selected) else ch
        print(
            f"  Channel {ch} / hardware {hw}: "
            f"{int(row['n_close'])} / {int(row['n_compared_buffers'])} buffers matched "
            f"({row['percent_match']:.2f}%), "
            f"max abs. error = {row['max_abs_error']:.6g}"
        )

    print("\nThreshold-crossing sample comparison")
    print(
        "  Important: the online code stores index c from "
        "(diff[c] > threshold and diff[c+1] <= threshold). "
        "The actual crossing sample in the differentiated trace is therefore c+1."
    )

    for _, row in crossing_cmp.iterrows():
        ch = int(row["channel"])
        hw = selected[ch] if selected is not None and ch < len(selected) else ch

        print(f"\n  Channel {ch} / hardware {hw}:")
        print(f"    Online logged crossings: {int(row['n_online_logged_crossings'])}")
        print(f"    Replay logged-style crossings: {int(row['n_replay_logged_style_crossings'])}")
        print(
            f"    Exact logged-style sample matches: "
            f"{int(row['n_exact_logged_style_matches'])} / "
            f"{int(row['n_online_logged_crossings'])} "
            f"({row['percent_exact_logged_style_matches_vs_online']:.2f}%)"
        )
        print(
            f"    Matches if replay uses actual crossing sample c+1: "
            f"{int(row['n_matches_if_replay_uses_actual_crossing_sample_c_plus_1'])} / "
            f"{int(row['n_online_logged_crossings'])} "
            f"({row['percent_matches_if_replay_uses_actual_crossing_sample_c_plus_1']:.2f}%)"
        )
        print(
            f"    Online crossings missing from replay logged-style set: "
            f"{int(row['n_online_missing_from_replay_logged_style'])}"
        )
        print(
            f"    Replay logged-style crossings extra vs online: "
            f"{int(row['n_replay_logged_style_extra_vs_online'])}"
        )

    print("\nDecoder agreement from runtime table")
    for _, row in runtime_decision_summary.iterrows():
        print(
            f"  {row['comparison']}: "
            f"{int(row['n_matches'])} / {int(row['n_samples'])} decisions matched "
            f"({row['percent_decoder_agreement']:.2f}%), "
            f"mismatches = {int(row['n_mismatches'])}"
        )

    print("\nReplay decoder agreement with HDF5 feature-derived decoder")
    for _, row in replay_decision_summary.iterrows():
        print(
            f"  {row['comparison']}: "
            f"{int(row['n_matches'])} / {int(row['n_samples'])} decisions matched "
            f"({row['percent_decoder_agreement']:.2f}%), "
            f"mismatches = {int(row['n_mismatches'])}"
        )

    print("\n================================================================\n")


def save_outputs(output_dir, basename, data, replay, feature_cmp, spike_thr_cmp,
                 crossing_cmp, runtime_decision_summary, runtime_valid,
                 runtime_mismatches, replay_decision_summary):
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_cmp.to_csv(output_dir / f"{basename}_feature_replay_comparison.csv", index=False)
    spike_thr_cmp.to_csv(output_dir / f"{basename}_spike_threshold_comparison.csv", index=False)
    crossing_cmp.to_csv(output_dir / f"{basename}_crossing_sample_comparison.csv", index=False)
    runtime_decision_summary.to_csv(output_dir / f"{basename}_runtime_decoder_agreement.csv", index=False)
    replay_decision_summary.to_csv(output_dir / f"{basename}_replay_decoder_agreement.csv", index=False)

    runtime_valid.to_csv(output_dir / f"{basename}_runtime_decoder_recomputed_table.csv", index=False)
    runtime_mismatches.to_csv(output_dir / f"{basename}_runtime_decoder_mismatches.csv", index=False)

    replay["replay_crossings"].to_csv(output_dir / f"{basename}_replay_crossings_logged_style.csv", index=False)
    replay["replay_actual_crossings"].to_csv(output_dir / f"{basename}_replay_crossings_actual_c_plus_1.csv", index=False)

    selected = data["selected_channels"]
    selected_text = ",".join(map(str, selected)) if selected is not None else "not available"

    # Build thesis-ready text
    def fmt_percent(x):
        return "nan" if not np.isfinite(x) else f"{x:.2f}"

    active_row = runtime_decision_summary[
        runtime_decision_summary["comparison"] == "active_runtime_samples"
    ].iloc[0]

    replay_row = replay_decision_summary.iloc[0]

    text = []
    text.append("Offline decoder replay summary for thesis")
    text.append("==========================================")
    text.append("")
    text.append(f"Selected hardware channels: {selected_text}")
    text.append(f"Raw buffers saved: {data['raw_buffers'].shape[0]}")
    text.append(f"Buffers replayed through neural decoder: {len(replay['processed_buffer_idx'])}")
    text.append("")

    text.append("Feature replay compared with online HDF5 logs:")
    for _, row in feature_cmp.iterrows():
        text.append(
            f"- {row['name']}: {int(row['n_exact_or_close'])} / "
            f"{int(row['n_compared'])} values matched "
            f"({fmt_percent(row['percent_match'])}%), "
            f"mean absolute error {row['mean_abs_error']:.6g}, "
            f"maximum absolute error {row['max_abs_error']:.6g}."
        )

    text.append("")
    text.append("Threshold-crossing comparison:")
    for _, row in crossing_cmp.iterrows():
        ch = int(row["channel"])
        hw = selected[ch] if selected is not None and ch < len(selected) else ch
        text.append(
            f"- Channel {ch} / hardware {hw}: "
            f"{int(row['n_exact_logged_style_matches'])} / "
            f"{int(row['n_online_logged_crossings'])} online logged crossings "
            f"were reproduced using the same stored-index convention "
            f"({fmt_percent(row['percent_exact_logged_style_matches_vs_online'])}%)."
        )

    text.append("")
    text.append(
        "The original online detector stores crossing index c, where "
        "diff[c] is still above threshold and diff[c+1] crosses below threshold. "
        "Therefore, the actual crossing sample in the differentiated trace is one sample later than the stored index."
    )

    text.append("")
    text.append("Decoder agreement:")
    text.append(
        f"- Runtime-table decoder consistency during ACTIVE periods: "
        f"{int(active_row['n_matches'])} / {int(active_row['n_samples'])} "
        f"decisions matched "
        f"({fmt_percent(active_row['percent_decoder_agreement'])}%)."
    )
    text.append(
        f"- Offline replay decoder agreement with the HDF5 feature-derived decoder: "
        f"{int(replay_row['n_matches'])} / {int(replay_row['n_samples'])} "
        f"decisions matched "
        f"({fmt_percent(replay_row['percent_decoder_agreement'])}%)."
    )

    txt_path = output_dir / f"{basename}_thesis_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(text))

    print(f"[SAVED] {txt_path}")
    print(f"[SAVED] Output directory: {output_dir}")


# ============================================================
# MAIN
# ============================================================

def main():
    data = load_h5_data(H5_PATH)
    replay = replay_online_decoder(data)

    feature_cmp = compare_feature_histories(data, replay)
    spike_thr_cmp = compare_spike_thresholds(data, replay)
    crossing_cmp = compare_crossing_samples(data, replay)

    runtime_decision_summary, runtime_valid, runtime_mismatches = compare_decoder_from_runtime(RUNTIME_CSV)

    replay_decision_summary = compare_replay_decision_to_logged_feature_decision(data, replay)

    print_summary(
        data=data,
        replay=replay,
        feature_cmp=feature_cmp,
        spike_thr_cmp=spike_thr_cmp,
        crossing_cmp=crossing_cmp,
        runtime_decision_summary=runtime_decision_summary,
        replay_decision_summary=replay_decision_summary,
    )

    save_outputs(
        output_dir=OUTPUT_DIR,
        basename=OUTPUT_BASENAME,
        data=data,
        replay=replay,
        feature_cmp=feature_cmp,
        spike_thr_cmp=spike_thr_cmp,
        crossing_cmp=crossing_cmp,
        runtime_decision_summary=runtime_decision_summary,
        runtime_valid=runtime_valid,
        runtime_mismatches=runtime_mismatches,
        replay_decision_summary=replay_decision_summary,
    )


if __name__ == "__main__":
    main()