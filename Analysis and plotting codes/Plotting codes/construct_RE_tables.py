"""
Build behavioural analysis tables from rotary-encoder HDF5 recordings.

Purpose
-------
This script converts the raw HDF5 files from repeated rotary encoder sessions
into compact CSV tables that can be used for the behavioural results figures.

It creates:
1. behaviour_sessions.csv
   One row per HDF5 file/session.

2. behaviour_runtime_ticks.csv
   One row per saved trial-state tick. This is useful for example snippets,
   state timelines, and synchronization-style figures.

3. behaviour_steps.csv
   One row per motor-step event, with trial assignment and target-directed
   movement labels.

4. behaviour_trials.csv
   One row per trial, with success, duration, starting position, movement,
   directionality, and path-efficiency metrics.

5. behaviour_ttl_events.csv
   One row per detected TTL rising event. Only created from files that contain
   /bonsai/ttl_data and /bonsai/ttl_timestamps.

6. behaviour_ttl_summary.csv
   One row per file with TTL availability and simple TTL event counts.

Important interpretation
------------------------
The raw rotary encoder signal was not saved. Therefore, this analysis treats
logged motor-step events during ACTIVE trials as the behavioural output. These
are thresholded encoder-driven commands that were strong enough to move the
stage.

Recommended usage
-----------------
Run in a normal Python environment:

    python build_behaviour_tables.py

Before running, check DATA_DIR and OUTPUT_DIR below.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd


# ============================================================
# USER SETTINGS
# ============================================================

DATA_DIR = Path(
    os.getenv(
        "RE_ANALYSIS_DATA_DIR",
        "./data/re_analysis"
    )
)

OUTPUT_DIR = Path(
    os.getenv(
        "RE_ANALYSIS_TABLE_DIR",
        DATA_DIR / "analysis_tables"
    )
)

FILE_PATTERN = os.getenv(
    "RE_ANALYSIS_FILE_PATTERN",
    "recording_data_*_RE_N*.h5"
)

# Position target in the behavioural task. The script also reads active_target
# from the trial table when available. This value is used as fallback.
DEFAULT_TARGET_POSITION = 0

# Keep only encoder-generated active steps for behavioural movement metrics.
# If step_src is missing, active trial state is still used.
REQUIRE_ENCODER_STEP_SRC_FOR_ACTIVE_STEPS = True
ENCODER_STEP_SOURCES = {"ENC", "ENCODER", "ROTARY_ENCODER"}

# TTL edge detection settings. These should match the acquisition script.
TTL_HIGH_THRESHOLD_FALLBACK = 0.5
TTL_DEBOUNCE_SAMPLES_FALLBACK = 3
TTL_CHUNK_SIZE = 1000


# ============================================================
# SMALL UTILITIES
# ============================================================

def decode_array(arr: Any) -> np.ndarray:
    """Convert HDF5 string/byte arrays into clean numpy string arrays."""
    x = np.asarray(arr)
    if x.dtype.kind in {"S", "O"}:
        return np.array([
            item.decode("utf-8", errors="ignore") if isinstance(item, (bytes, bytearray)) else str(item)
            for item in x
        ], dtype=object)
    return x


def read_dataset(h5: h5py.File, path: str, default: Any = None) -> Any:
    """Read a dataset if it exists, otherwise return default."""
    if path not in h5:
        return default
    return decode_array(h5[path][()])


def read_attrs(group: h5py.Group) -> Dict[str, Any]:
    """Read HDF5 attributes into a normal dictionary."""
    out: Dict[str, Any] = {}
    for key, value in group.attrs.items():
        if isinstance(value, (bytes, bytearray)):
            out[key] = value.decode("utf-8", errors="ignore")
        else:
            out[key] = value.item() if hasattr(value, "item") else value
    return out


def to_datetime_series(values: Iterable[Any]) -> pd.Series:
    """Parse ISO timestamps robustly."""
    return pd.to_datetime(pd.Series(values), errors="coerce")


def seconds_from_t0(t: pd.Series, t0: pd.Timestamp) -> pd.Series:
    if pd.isna(t0):
        return pd.Series(np.nan, index=t.index)
    return (t - t0).dt.total_seconds()


def parse_file_metadata(path: Path) -> Dict[str, Any]:
    """Parse date and animal ID from names such as recording_data_260408_RE_N1.h5."""
    name = path.name
    match = re.search(r"recording_data_(\d{6})_RE_(N\d+)", name)

    if not match:
        return {
            "file_name": name,
            "recording_code": "",
            "recording_date": pd.NaT,
            "animal_id": "unknown",
        }

    code = match.group(1)
    animal = match.group(2)

    # Files use YYMMDD, e.g. 260408 = 2026-04-08.
    recording_date = pd.to_datetime("20" + code, format="%Y%m%d", errors="coerce")

    return {
        "file_name": name,
        "recording_code": code,
        "recording_date": recording_date,
        "animal_id": animal,
    }


def bool_from_reason(reason: Any) -> Tuple[bool, bool]:
    r = str(reason).upper()
    return r.startswith("SUCCESS"), r.startswith("TIMEOUT") or r == "TIMEOUT"


def as_clean_str_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str)


# ============================================================
# HDF5 TABLE READERS
# ============================================================

def load_runtime_ticks(h5: h5py.File, file_info: Dict[str, Any]) -> pd.DataFrame:
    """Load /trial tick table saved by process_data()."""
    if "trial/t" not in h5:
        return pd.DataFrame()

    required = {
        "t": read_dataset(h5, "trial/t"),
        "trial_counter": read_dataset(h5, "trial/counter"),
        "trial_state": read_dataset(h5, "trial/state"),
        "motor_pos": read_dataset(h5, "trial/pos"),
        "start_target": read_dataset(h5, "trial/start_target"),
        "active_target": read_dataset(h5, "trial/active_target"),
        "ttl_pulse_detected": read_dataset(h5, "trial/ttl_pulse_detected"),
        "ttl_pulse_time": read_dataset(h5, "trial/ttl_pulse_time"),
        "lick_detected": read_dataset(h5, "trial/lick_detected"),
        "lick_time": read_dataset(h5, "trial/lick_time"),
        "reward_delivered": read_dataset(h5, "trial/reward_delivered"),
    }

    data = {k: v for k, v in required.items() if v is not None}
    df = pd.DataFrame(data)

    if df.empty:
        return df

    df.insert(0, "file_name", file_info["file_name"])
    df.insert(1, "recording_code", file_info["recording_code"])
    df.insert(2, "recording_date", file_info["recording_date"])
    df.insert(3, "animal_id", file_info["animal_id"])

    df["t"] = to_datetime_series(df["t"])
    df = df.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    if not df.empty:
        t0 = df["t"].iloc[0]
        df["time_s"] = seconds_from_t0(df["t"], t0)

    numeric_cols = [
        "trial_counter", "motor_pos", "start_target", "active_target",
        "ttl_pulse_detected", "lick_detected", "reward_delivered",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "trial_state" in df.columns:
        df["trial_state"] = as_clean_str_series(df["trial_state"])

    return df


def load_trial_ends(h5: h5py.File) -> pd.DataFrame:
    """Load trial end table."""
    if "trial/end_t" not in h5:
        return pd.DataFrame(columns=["end_t", "trial_counter", "end_reason"])

    df = pd.DataFrame({
        "end_t": read_dataset(h5, "trial/end_t"),
        "trial_counter": read_dataset(h5, "trial/end_counter"),
        "end_reason": read_dataset(h5, "trial/end_reason"),
    })
    df["end_t"] = to_datetime_series(df["end_t"])
    df["trial_counter"] = pd.to_numeric(df["trial_counter"], errors="coerce")
    df["end_reason"] = as_clean_str_series(df["end_reason"])

    success_timeout = df["end_reason"].apply(bool_from_reason)
    df["success"] = [x[0] for x in success_timeout]
    df["timeout"] = [x[1] for x in success_timeout]

    return df.dropna(subset=["end_t", "trial_counter"]).reset_index(drop=True)


def load_motor_steps(h5: h5py.File, file_info: Dict[str, Any], session_t0: Optional[pd.Timestamp]) -> pd.DataFrame:
    """Load /motor/step_* table."""
    if "motor/step_t" not in h5:
        return pd.DataFrame()

    n_steps = len(h5["motor/step_t"])

    df = pd.DataFrame({
        "step_t": read_dataset(h5, "motor/step_t"),
        "step_dir": read_dataset(h5, "motor/step_dir"),
        "step_pos": read_dataset(h5, "motor/step_pos"),
        "step_src": read_dataset(h5, "motor/step_src", default=np.array([""] * n_steps)),
    })

    df.insert(0, "file_name", file_info["file_name"])
    df.insert(1, "recording_code", file_info["recording_code"])
    df.insert(2, "recording_date", file_info["recording_date"])
    df.insert(3, "animal_id", file_info["animal_id"])

    df["step_t"] = to_datetime_series(df["step_t"])
    df = df.dropna(subset=["step_t"]).sort_values("step_t").reset_index(drop=True)

    if session_t0 is not None and not pd.isna(session_t0):
        df["time_s"] = seconds_from_t0(df["step_t"], session_t0)
    else:
        df["time_s"] = np.nan

    df["step_dir"] = pd.to_numeric(df["step_dir"], errors="coerce")
    df["step_pos"] = pd.to_numeric(df["step_pos"], errors="coerce")
    df["step_src"] = as_clean_str_series(df["step_src"])

    return df


# ============================================================
# STEP AND TRIAL DERIVED METRICS
# ============================================================

def assign_steps_to_runtime(steps: pd.DataFrame, runtime: pd.DataFrame) -> pd.DataFrame:
    """Assign each step to the latest saved runtime tick before the step timestamp."""
    if steps.empty:
        return steps

    if runtime.empty:
        out = steps.copy()
        out["trial_counter"] = np.nan
        out["trial_state"] = ""
        out["motor_pos_tick"] = np.nan
        out["start_target"] = np.nan
        out["active_target"] = DEFAULT_TARGET_POSITION
        return out

    left = steps.sort_values("step_t").copy()
    right_cols = ["t", "trial_counter", "trial_state", "motor_pos", "start_target", "active_target"]
    right = runtime[right_cols].sort_values("t").copy()

    out = pd.merge_asof(
        left,
        right,
        left_on="step_t",
        right_on="t",
        direction="backward",
    )
    out = out.rename(columns={"t": "matched_runtime_t", "motor_pos": "motor_pos_tick"})

    out["trial_state"] = as_clean_str_series(out.get("trial_state", pd.Series(index=out.index, dtype=object)))
    out["active_target"] = pd.to_numeric(
        out.get("active_target", DEFAULT_TARGET_POSITION),
        errors="coerce",
    ).fillna(DEFAULT_TARGET_POSITION)
    out["start_target"] = pd.to_numeric(out.get("start_target", np.nan), errors="coerce")

    return out


def annotate_step_directionality(steps: pd.DataFrame) -> pd.DataFrame:
    """Add before/after distance and toward-target labels to motor steps."""
    if steps.empty:
        return steps

    df = steps.copy()

    df["is_active_step"] = df["trial_state"].astype(str).eq("ACTIVE")

    if "step_src" in df.columns and REQUIRE_ENCODER_STEP_SRC_FOR_ACTIVE_STEPS:
        df["is_encoder_step"] = df["step_src"].astype(str).str.upper().isin(ENCODER_STEP_SOURCES)
    else:
        df["is_encoder_step"] = True

    df["is_active_encoder_step"] = df["is_active_step"] & df["is_encoder_step"]

    # For discrete steps, step_pos is the destination and step_dir is +/-1.
    # The previous position is therefore destination - direction.
    df["position_after"] = pd.to_numeric(df["step_pos"], errors="coerce")
    df["position_before_est"] = df["position_after"] - pd.to_numeric(df["step_dir"], errors="coerce")
    df["target_position"] = pd.to_numeric(df["active_target"], errors="coerce").fillna(DEFAULT_TARGET_POSITION)

    df["distance_before"] = (df["position_before_est"] - df["target_position"]).abs()
    df["distance_after"] = (df["position_after"] - df["target_position"]).abs()
    df["delta_distance"] = df["distance_after"] - df["distance_before"]

    df["toward_target"] = df["delta_distance"] < 0
    df["away_from_target"] = df["delta_distance"] > 0
    df["neutral_to_target"] = df["delta_distance"] == 0

    df["valid_discrete_step"] = (
        df["is_active_encoder_step"]
        & df["step_dir"].isin([-1, 1])
        & df["position_after"].notna()
        & df["target_position"].notna()
    )

    return df


def build_trial_table(
    file_info: Dict[str, Any],
    runtime: pd.DataFrame,
    trial_ends: pd.DataFrame,
    steps: pd.DataFrame,
    has_ttl_data: bool,
) -> pd.DataFrame:
    """Create one row per trial with behavioural performance metrics."""
    if runtime.empty and trial_ends.empty:
        return pd.DataFrame()

    counters = sorted(
        set(pd.to_numeric(runtime.get("trial_counter", pd.Series(dtype=float)), errors="coerce").dropna().astype(int).unique())
        | set(pd.to_numeric(trial_ends.get("trial_counter", pd.Series(dtype=float)), errors="coerce").dropna().astype(int).unique())
    )

    rows: List[Dict[str, Any]] = []

    for counter in counters:
        if counter <= 0:
            continue

        rt = runtime[pd.to_numeric(runtime["trial_counter"], errors="coerce") == counter].copy() if not runtime.empty else pd.DataFrame()
        end = trial_ends[pd.to_numeric(trial_ends["trial_counter"], errors="coerce") == counter].copy() if not trial_ends.empty else pd.DataFrame()
        st = steps[pd.to_numeric(steps.get("trial_counter", pd.Series(dtype=float)), errors="coerce") == counter].copy() if not steps.empty else pd.DataFrame()

        active_rt = rt[rt["trial_state"].astype(str) == "ACTIVE"].copy() if not rt.empty and "trial_state" in rt.columns else pd.DataFrame()
        positioning_rt = rt[rt["trial_state"].astype(str) == "POSITIONING"].copy() if not rt.empty and "trial_state" in rt.columns else pd.DataFrame()

        start_t = rt["t"].min() if not rt.empty else pd.NaT
        active_start_t = active_rt["t"].min() if not active_rt.empty else pd.NaT
        end_t = end["end_t"].min() if not end.empty else (rt["t"].max() if not rt.empty else pd.NaT)

        end_reason = end["end_reason"].iloc[0] if not end.empty else ""
        success, timeout = bool_from_reason(end_reason)

        if not active_rt.empty and "start_target" in active_rt.columns:
            start_position_series = pd.to_numeric(active_rt["start_target"], errors="coerce").dropna()
            start_position = float(start_position_series.iloc[0]) if len(start_position_series) else np.nan
        elif not positioning_rt.empty and "start_target" in positioning_rt.columns:
            start_position_series = pd.to_numeric(positioning_rt["start_target"], errors="coerce").dropna()
            start_position = float(start_position_series.iloc[-1]) if len(start_position_series) else np.nan
        else:
            start_position = np.nan

        if not active_rt.empty and "active_target" in active_rt.columns:
            target_series = pd.to_numeric(active_rt["active_target"], errors="coerce").dropna()
            target_position = float(target_series.iloc[0]) if len(target_series) else DEFAULT_TARGET_POSITION
        else:
            target_position = DEFAULT_TARGET_POSITION

        if not active_rt.empty and "motor_pos" in active_rt.columns:
            active_positions = pd.to_numeric(active_rt["motor_pos"], errors="coerce")
            valid_positions = active_positions.dropna()

            end_position = float(valid_positions.iloc[-1]) if len(valid_positions) else np.nan
            min_distance_to_target = float((valid_positions - target_position).abs().min()) if len(valid_positions) else np.nan
            reached_target_ever = bool(((valid_positions - target_position).abs() <= 0).any()) if len(valid_positions) else False
        else:
            end_position = np.nan
            min_distance_to_target = np.nan
            reached_target_ever = False

        active_steps = st[st.get("valid_discrete_step", False) == True].copy() if not st.empty else pd.DataFrame()

        n_steps = int(len(active_steps))
        n_toward = int(active_steps["toward_target"].sum()) if n_steps else 0
        n_away = int(active_steps["away_from_target"].sum()) if n_steps else 0
        n_neutral = int(active_steps["neutral_to_target"].sum()) if n_steps else 0

        if pd.notna(start_position) and pd.notna(target_position):
            minimum_required_steps = abs(start_position - target_position)
        else:
            minimum_required_steps = np.nan

        if n_steps > 0 and pd.notna(minimum_required_steps):
            path_efficiency = minimum_required_steps / n_steps
            first_active_step_t = active_steps["step_t"].min()
            first_step_latency_s = (
                (first_active_step_t - active_start_t).total_seconds()
                if pd.notna(active_start_t) and pd.notna(first_active_step_t)
                else np.nan
            )
        else:
            path_efficiency = np.nan
            first_step_latency_s = np.nan

        active_duration_s = (
            (end_t - active_start_t).total_seconds()
            if pd.notna(end_t) and pd.notna(active_start_t)
            else np.nan
        )
        total_duration_s = (
            (end_t - start_t).total_seconds()
            if pd.notna(end_t) and pd.notna(start_t)
            else np.nan
        )

        if not active_rt.empty:
            lick_detected_any = bool(pd.to_numeric(active_rt.get("lick_detected", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(int).any())
            ttl_pulse_detected_any = bool(pd.to_numeric(active_rt.get("ttl_pulse_detected", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(int).any())
            reward_delivered_any = bool(pd.to_numeric(active_rt.get("reward_delivered", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(int).any())
        else:
            lick_detected_any = False
            ttl_pulse_detected_any = False
            reward_delivered_any = False

        final_distance_to_target = abs(end_position - target_position) if pd.notna(end_position) and pd.notna(target_position) else np.nan

        rows.append({
            **file_info,
            "trial_counter": counter,
            "start_t": start_t,
            "active_start_t": active_start_t,
            "end_t": end_t,
            "end_reason": end_reason,
            "success": success,
            "timeout": timeout,
            "start_position": start_position,
            "target_position": target_position,
            "end_position": end_position,
            "minimum_required_steps": minimum_required_steps,
            "active_duration_s": active_duration_s,
            "total_duration_s": total_duration_s,
            "n_active_encoder_steps": n_steps,
            "n_toward_target_steps": n_toward,
            "n_away_from_target_steps": n_away,
            "n_neutral_steps": n_neutral,
            "frac_toward_target_steps": n_toward / n_steps if n_steps else np.nan,
            "frac_away_from_target_steps": n_away / n_steps if n_steps else np.nan,
            "path_efficiency": path_efficiency,
            "first_step_latency_s": first_step_latency_s,
            "min_distance_to_target": min_distance_to_target,
            "final_distance_to_target": final_distance_to_target,
            "reached_target_ever": reached_target_ever,
            "has_ttl_data": has_ttl_data,
            "ttl_pulse_detected_any_active_tick": ttl_pulse_detected_any,
            "lick_detected_any_active_tick": lick_detected_any,
            "reward_delivered_any_active_tick": reward_delivered_any,
        })

    return pd.DataFrame(rows)


# ============================================================
# TTL SUMMARIES
# ============================================================

def detect_ttl_events(h5: h5py.File, file_info: Dict[str, Any], runtime: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Detect low-to-high TTL events from raw TTL buffers if present."""
    summary = {
        **file_info,
        "has_ttl_data": False,
        "n_ttl_buffers": 0,
        "n_ttl_events": 0,
        "n_ttl_events_active": 0,
        "n_ttl_events_nonactive": 0,
        "ttl_high_threshold": np.nan,
        "ttl_debounce_samples": np.nan,
    }

    if "bonsai/ttl_data" not in h5 or "bonsai/ttl_timestamps" not in h5:
        return pd.DataFrame(), summary

    ttl_data = h5["bonsai/ttl_data"]
    ttl_ts_raw = read_dataset(h5, "bonsai/ttl_timestamps")
    ttl_t = to_datetime_series(ttl_ts_raw)

    n_buffers = int(ttl_data.shape[0])
    summary["has_ttl_data"] = True
    summary["n_ttl_buffers"] = n_buffers

    meta_attrs = read_attrs(h5["meta"]) if "meta" in h5 else {}
    threshold = float(meta_attrs.get("ttl_high_threshold", TTL_HIGH_THRESHOLD_FALLBACK))
    debounce = int(meta_attrs.get("ttl_debounce_samples", TTL_DEBOUNCE_SAMPLES_FALLBACK))

    summary["ttl_high_threshold"] = threshold
    summary["ttl_debounce_samples"] = debounce

    buffer_high = np.zeros(n_buffers, dtype=bool)
    high_count = np.zeros(n_buffers, dtype=np.int32)

    for start in range(0, n_buffers, TTL_CHUNK_SIZE):
        stop = min(start + TTL_CHUNK_SIZE, n_buffers)
        chunk = ttl_data[start:stop]
        counts = np.sum(chunk >= threshold, axis=1)
        high_count[start:stop] = counts
        buffer_high[start:stop] = counts >= debounce

    previous_high = np.r_[False, buffer_high[:-1]]
    rising = buffer_high & ~previous_high
    event_idx = np.where(rising)[0]

    if len(event_idx) == 0:
        return pd.DataFrame(), summary

    events = pd.DataFrame({
        **{k: [v] * len(event_idx) for k, v in file_info.items()},
        "ttl_buffer_index": event_idx,
        "ttl_t": ttl_t.iloc[event_idx].to_numpy(),
        "ttl_high_count": high_count[event_idx],
    })

    if not runtime.empty:
        rt = runtime[["t", "trial_counter", "trial_state", "motor_pos", "start_target", "active_target"]].sort_values("t").copy()
        events = events.sort_values("ttl_t").copy()
        events = pd.merge_asof(
            events,
            rt,
            left_on="ttl_t",
            right_on="t",
            direction="backward",
        )
        events = events.rename(columns={"t": "matched_runtime_t"})
        events["trial_state"] = as_clean_str_series(events["trial_state"])
        events["is_active_ttl_event"] = events["trial_state"].eq("ACTIVE")
    else:
        events["trial_counter"] = np.nan
        events["trial_state"] = ""
        events["is_active_ttl_event"] = False

    summary["n_ttl_events"] = int(len(events))
    summary["n_ttl_events_active"] = int(events["is_active_ttl_event"].sum())
    summary["n_ttl_events_nonactive"] = int(len(events) - events["is_active_ttl_event"].sum())

    return events, summary


# ============================================================
# SESSION SUMMARY
# ============================================================

def build_session_summary(
    path: Path,
    file_info: Dict[str, Any],
    h5: h5py.File,
    runtime: pd.DataFrame,
    trial_table: pd.DataFrame,
    steps: pd.DataFrame,
    ttl_summary: Dict[str, Any],
) -> Dict[str, Any]:
    meta_attrs = read_attrs(h5["meta"]) if "meta" in h5 else {}
    run_attrs = read_attrs(h5["run"]) if "run" in h5 else {}

    if not runtime.empty:
        session_start_t = runtime["t"].min()
        session_end_t = runtime["t"].max()
        duration_s = (session_end_t - session_start_t).total_seconds()
        motor_min = pd.to_numeric(runtime["motor_pos"], errors="coerce").min()
        motor_max = pd.to_numeric(runtime["motor_pos"], errors="coerce").max()
    else:
        session_start_t = pd.NaT
        session_end_t = pd.NaT
        duration_s = np.nan
        motor_min = np.nan
        motor_max = np.nan

    n_trials = len(trial_table)
    n_success = int(trial_table["success"].sum()) if n_trials and "success" in trial_table.columns else 0
    n_timeout = int(trial_table["timeout"].sum()) if n_trials and "timeout" in trial_table.columns else 0

    active_steps = steps[steps.get("valid_discrete_step", False) == True] if not steps.empty else pd.DataFrame()

    return {
        **file_info,
        "file_path": str(path),
        "file_size_mb": path.stat().st_size / 1_000_000,
        "session_start_t": session_start_t,
        "session_end_t": session_end_t,
        "session_duration_s": duration_s,
        "n_runtime_ticks": len(runtime),
        "n_trials": n_trials,
        "n_success": n_success,
        "n_timeout": n_timeout,
        "success_rate": n_success / n_trials if n_trials else np.nan,
        "median_active_duration_s": trial_table["active_duration_s"].median() if n_trials and "active_duration_s" in trial_table.columns else np.nan,
        "mean_active_duration_s": trial_table["active_duration_s"].mean() if n_trials and "active_duration_s" in trial_table.columns else np.nan,
        "n_motor_steps_total": len(steps),
        "n_active_encoder_steps": len(active_steps),
        "frac_toward_target_steps": active_steps["toward_target"].mean() if len(active_steps) else np.nan,
        "median_path_efficiency": trial_table["path_efficiency"].median() if n_trials and "path_efficiency" in trial_table.columns else np.nan,
        "motor_position_min": motor_min,
        "motor_position_max": motor_max,
        "has_camera_data": "camera/frame_number" in h5,
        "has_ttl_data": bool(ttl_summary.get("has_ttl_data", False)),
        "n_ttl_buffers": ttl_summary.get("n_ttl_buffers", 0),
        "n_ttl_events": ttl_summary.get("n_ttl_events", 0),
        "n_ttl_events_active": ttl_summary.get("n_ttl_events_active", 0),
        "max_trial_duration_s": meta_attrs.get("max_trial_duration_s", np.nan),
        "position_tolerance": meta_attrs.get("position_tolerance", np.nan),
        "max_travel": meta_attrs.get("max_travel", np.nan),
        "reward_gate_mode": meta_attrs.get("reward_gate_mode", ""),
        "control_mode": meta_attrs.get("control_mode", ""),
        "start_pressed_time": run_attrs.get("start_pressed_time", ""),
    }


# ============================================================
# CROSS-SESSION ORDERING
# ============================================================

def add_session_and_learning_order(
    sessions: pd.DataFrame,
    runtime: pd.DataFrame,
    steps: pd.DataFrame,
    trials: pd.DataFrame,
    ttl_events: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Add chronological session/trial order and early/late labels."""
    if sessions.empty:
        return sessions, runtime, steps, trials, ttl_events

    sessions = sessions.sort_values(["recording_date", "animal_id", "file_name"]).reset_index(drop=True)
    sessions["session_index_global"] = np.arange(1, len(sessions) + 1)
    sessions["session_index_animal"] = sessions.groupby("animal_id").cumcount() + 1

    order_cols = ["file_name", "session_index_global", "session_index_animal"]

    def merge_order(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        out = df.merge(sessions[order_cols], on="file_name", how="left")
        return out

    runtime = merge_order(runtime)
    steps = merge_order(steps)
    trials = merge_order(trials)
    ttl_events = merge_order(ttl_events)

    if not trials.empty:
        trials = trials.sort_values(["animal_id", "recording_date", "session_index_animal", "trial_counter"]).reset_index(drop=True)
        trials["trial_index_animal"] = trials.groupby("animal_id").cumcount() + 1
        trials["n_trials_animal"] = trials.groupby("animal_id")["trial_index_animal"].transform("max")

        trials["learning_period"] = np.where(
            trials["trial_index_animal"] <= (trials["n_trials_animal"] / 2.0),
            "early",
            "late",
        )

        trials["session_half_animal"] = np.where(
            trials["session_index_animal"] <= (trials.groupby("animal_id")["session_index_animal"].transform("max") / 2.0),
            "early_sessions",
            "late_sessions",
        )

        period_cols = ["file_name", "trial_counter", "trial_index_animal", "learning_period", "session_half_animal"]

        period_df = trials[period_cols].copy()

        if not steps.empty:
            steps = steps.merge(period_df, on=["file_name", "trial_counter"], how="left")

        if not runtime.empty:
            runtime = runtime.merge(period_df, on=["file_name", "trial_counter"], how="left")

        if not ttl_events.empty:
            ttl_events = ttl_events.merge(period_df, on=["file_name", "trial_counter"], how="left")

    return sessions, runtime, steps, trials, ttl_events


# ============================================================
# MAIN PIPELINE
# ============================================================

def process_file(path: Path):
    file_info = parse_file_metadata(path)

    print(f"[LOAD] {path.name}")

    with h5py.File(path, "r") as h5:
        runtime = load_runtime_ticks(h5, file_info)
        session_t0 = runtime["t"].min() if not runtime.empty else None

        trial_ends = load_trial_ends(h5)

        steps_raw = load_motor_steps(h5, file_info, session_t0)
        steps_assigned = assign_steps_to_runtime(steps_raw, runtime)
        steps = annotate_step_directionality(steps_assigned)

        ttl_events, ttl_summary = detect_ttl_events(h5, file_info, runtime)

        trial_table = build_trial_table(
            file_info=file_info,
            runtime=runtime,
            trial_ends=trial_ends,
            steps=steps,
            has_ttl_data=bool(ttl_summary.get("has_ttl_data", False)),
        )

        session_summary = build_session_summary(
            path=path,
            file_info=file_info,
            h5=h5,
            runtime=runtime,
            trial_table=trial_table,
            steps=steps,
            ttl_summary=ttl_summary,
        )

    return runtime, steps, trial_table, ttl_events, session_summary, ttl_summary


def main() -> None:
    files = sorted(DATA_DIR.glob(FILE_PATTERN))

    if not files:
        raise FileNotFoundError(f"No files matched {FILE_PATTERN!r} in {DATA_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_runtime: List[pd.DataFrame] = []
    all_steps: List[pd.DataFrame] = []
    all_trials: List[pd.DataFrame] = []
    all_ttl_events: List[pd.DataFrame] = []

    session_rows: List[Dict[str, Any]] = []
    ttl_summary_rows: List[Dict[str, Any]] = []

    for path in files:
        runtime, steps, trials, ttl_events, session_summary, ttl_summary = process_file(path)

        all_runtime.append(runtime)
        all_steps.append(steps)
        all_trials.append(trials)

        if not ttl_events.empty:
            all_ttl_events.append(ttl_events)

        session_rows.append(session_summary)
        ttl_summary_rows.append(ttl_summary)

    sessions_df = pd.DataFrame(session_rows)
    runtime_df = pd.concat(all_runtime, ignore_index=True) if all_runtime else pd.DataFrame()
    steps_df = pd.concat(all_steps, ignore_index=True) if all_steps else pd.DataFrame()
    trials_df = pd.concat(all_trials, ignore_index=True) if all_trials else pd.DataFrame()
    ttl_events_df = pd.concat(all_ttl_events, ignore_index=True) if all_ttl_events else pd.DataFrame()
    ttl_summary_df = pd.DataFrame(ttl_summary_rows)

    sessions_df, runtime_df, steps_df, trials_df, ttl_events_df = add_session_and_learning_order(
        sessions=sessions_df,
        runtime=runtime_df,
        steps=steps_df,
        trials=trials_df,
        ttl_events=ttl_events_df,
    )

    outputs = {
        "behaviour_sessions.csv": sessions_df,
        "behaviour_runtime_ticks.csv": runtime_df,
        "behaviour_steps.csv": steps_df,
        "behaviour_trials.csv": trials_df,
        "behaviour_ttl_events.csv": ttl_events_df,
        "behaviour_ttl_summary.csv": ttl_summary_df,
    }

    for name, df in outputs.items():
        out_path = OUTPUT_DIR / name
        df.to_csv(out_path, index=False)
        print(f"[SAVED] {out_path} ({len(df)} rows, {len(df.columns)} columns)")

    print("\n================ BEHAVIOURAL TABLE BUILD SUMMARY ================")
    print(f"Files processed: {len(files)}")
    print(f"Sessions table rows: {len(sessions_df)}")
    print(f"Trial rows: {len(trials_df)}")
    print(f"Step rows: {len(steps_df)}")
    print(f"Runtime tick rows: {len(runtime_df)}")
    print(f"TTL event rows: {len(ttl_events_df)}")

    if not sessions_df.empty:
        print("\nPer animal:")
        per_animal = sessions_df.groupby("animal_id").agg(
            sessions=("file_name", "count"),
            trials=("n_trials", "sum"),
            successes=("n_success", "sum"),
            active_encoder_steps=("n_active_encoder_steps", "sum"),
        )
        per_animal["success_rate"] = per_animal["successes"] / per_animal["trials"]
        print(per_animal.to_string())

    print("\nDone.")
    print("Main tables for plots:")
    print(f"- {OUTPUT_DIR / 'behaviour_trials.csv'}")
    print(f"- {OUTPUT_DIR / 'behaviour_steps.csv'}")
    print(f"- {OUTPUT_DIR / 'behaviour_runtime_ticks.csv'}")
    print(f"- {OUTPUT_DIR / 'behaviour_ttl_events.csv'}")


if __name__ == "__main__":
    main()