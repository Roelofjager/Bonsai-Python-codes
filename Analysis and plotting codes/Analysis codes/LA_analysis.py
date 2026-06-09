import os
import sys
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# LA / BMI HDF5 ANALYSIS SCRIPT
# Adapted from the RE analysis script for the LA file structure.
#
# Main difference:
# - RE_analysis.py expects rich per-tick trial rows in /trial.
# - LA_Experiment_1205_StopAtZero.py stores only trial endings in /trial
#   and stores the continuous per-call state snapshots in /viz.
# - Therefore, this script reconstructs trial_rows from /viz.
# ============================================================


def read_str_dataset(ds):
    arr = ds[()]
    if getattr(arr, "dtype", None) is not None and arr.dtype.kind in ("S", "O"):
        return np.array([
            x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in arr
        ])
    return arr


def load_group_dict(g):
    out = {}
    for key in g.keys():
        obj = g[key]
        if isinstance(obj, h5py.Dataset):
            if obj.dtype.kind in ("S", "O"):
                out[key] = read_str_dataset(obj)
            else:
                out[key] = obj[()]
    return out


def dict_to_df_same_length(d):
    if not d:
        return pd.DataFrame()

    lengths = {}
    for k, v in d.items():
        try:
            lengths[k] = len(v)
        except TypeError:
            lengths[k] = 1

    if not lengths:
        return pd.DataFrame()

    common_len = max(set(lengths.values()), key=list(lengths.values()).count)
    kept = {k: v for k, v in d.items() if lengths[k] == common_len}
    dropped = {k: lengths[k] for k in d if lengths[k] != common_len}

    if dropped:
        print("[WARN] Dropped columns with mismatched lengths:", dropped)

    return pd.DataFrame(kept)


def load_h5(path):
    out = {}
    with h5py.File(path, "r") as h5:
        out["meta"] = dict(h5["meta"].attrs.items()) if "meta" in h5 else {}
        out["run"] = dict(h5["run"].attrs.items()) if "run" in h5 else {}

        out["trial_raw"] = load_group_dict(h5["trial"]) if "trial" in h5 else {}
        out["motor"] = load_group_dict(h5["motor"]) if "motor" in h5 else {}
        out["viz"] = load_group_dict(h5["viz"]) if "viz" in h5 else {}
        out["neural"] = load_group_dict(h5["neural"]) if "neural" in h5 else {}
        out["camera"] = load_group_dict(h5["camera"]) if "camera" in h5 else {}

        if "firing_rate" in h5:
            out["firing_rate"] = h5["firing_rate"][()]
        else:
            out["firing_rate"] = np.empty((0, 0))

        if "thr_hi_hist" in h5:
            out["thr_hi_hist"] = h5["thr_hi_hist"][()]
        else:
            out["thr_hi_hist"] = np.empty((0, 0))

        if "thr_lo_hist" in h5:
            out["thr_lo_hist"] = h5["thr_lo_hist"][()]
        else:
            out["thr_lo_hist"] = np.empty((0, 0))

        if "timestamps" in h5:
            out["timestamps"] = read_str_dataset(h5["timestamps"])
        else:
            out["timestamps"] = np.array([])

    return out


def build_trial_rows_from_viz(viz_dict):
    """
    Reconstruct the per-call trial rows from /viz.

    LA saves these fields:
    timestamps, motor_pos, target_pos, decision, awaiting_step,
    awaiting_goto, trial_counter, trial_state, ema_fr, thr_hi, thr_lo,
    cmd, ttl_pulse_detected, lick_detected, last_lick_time, reward_delivered.
    """
    if not viz_dict or "trial_counter" not in viz_dict:
        return pd.DataFrame()

    n = len(viz_dict["trial_counter"])

    def get_col(name, default):
        if name not in viz_dict:
            return np.array([default] * n)
        arr = viz_dict[name]
        if len(arr) != n:
            print(f"[WARN] /viz/{name} length mismatch. Expected {n}, got {len(arr)}. Filling default.")
            return np.array([default] * n)
        return arr

    df = pd.DataFrame({
        "t": get_col("timestamps", ""),
        "counter": get_col("trial_counter", 0),
        "state": get_col("trial_state", ""),
        "pos": get_col("motor_pos", np.nan),
        "target_pos": get_col("target_pos", np.nan),
        "decision": get_col("decision", np.nan),
        "awaiting_step": get_col("awaiting_step", 0),
        "awaiting_goto": get_col("awaiting_goto", 0),
        "cmd": get_col("cmd", ""),
        "ttl_pulse_detected": get_col("ttl_pulse_detected", 0),
        "lick_detected": get_col("lick_detected", 0),
        "last_lick_time": get_col("last_lick_time", ""),
        "reward_delivered": get_col("reward_delivered", 0),
    })

    df["t"] = pd.to_datetime(df["t"], errors="coerce")
    df["counter"] = pd.to_numeric(df["counter"], errors="coerce")
    df["pos"] = pd.to_numeric(df["pos"], errors="coerce")
    df["target_pos"] = pd.to_numeric(df["target_pos"], errors="coerce")
    df["decision"] = pd.to_numeric(df["decision"], errors="coerce")

    return df


def extract_trial_end_df(trial_raw):
    needed = {"end_t", "end_counter", "end_reason"}
    if not needed.issubset(trial_raw.keys()):
        return pd.DataFrame()

    lengths = {k: len(trial_raw[k]) for k in needed}
    if len(set(lengths.values())) != 1:
        min_len = min(lengths.values())
        print("[WARN] Trial end arrays have mismatched lengths, truncating to", min_len)
        data = {k: trial_raw[k][:min_len] for k in needed}
    else:
        data = {k: trial_raw[k] for k in needed}

    te = pd.DataFrame(data)
    te["end_t"] = pd.to_datetime(te["end_t"], errors="coerce")
    te["end_counter"] = pd.to_numeric(te["end_counter"], errors="coerce")
    te["end_reason"] = te["end_reason"].astype(str)
    return te


def extract_step_df(motor_dict):
    needed = {"step_t", "step_dir", "step_pos"}
    if not needed.issubset(motor_dict.keys()):
        return pd.DataFrame()

    lengths = {k: len(motor_dict[k]) for k in needed}

    if len(set(lengths.values())) != 1:
        min_len = min(lengths.values())
        print("[WARN] Step arrays have mismatched lengths, truncating to", min_len)
        data = {k: motor_dict[k][:min_len] for k in needed}
    else:
        data = {k: motor_dict[k] for k in needed}

    df = pd.DataFrame(data)

    # ------------------------------------------------------------
    # Basic parsing
    # ------------------------------------------------------------
    df["step_t"] = pd.to_datetime(df["step_t"], errors="coerce")

    # Keep original raw values for debugging
    df["step_dir_raw"] = df["step_dir"].astype(str).str.strip()

    # ------------------------------------------------------------
    # Robust direction conversion
    #
    # Some files store:
    #   "F" / "B"
    #
    # Other files store:
    #   "1" / "-1"
    #
    # Handle both.
    # ------------------------------------------------------------
    direction_map = {
        "F": 1,
        "B": -1,
        "1": 1,
        "-1": -1,
        "1.0": 1,
        "-1.0": -1,
    }

    df["step_dir"] = df["step_dir_raw"].map(direction_map)

    # Fallback numeric conversion for any unmapped values
    missing = df["step_dir"].isna()

    if missing.any():
        df.loc[missing, "step_dir"] = pd.to_numeric(
            df.loc[missing, "step_dir_raw"],
            errors="coerce"
        )

    df["step_dir"] = pd.to_numeric(df["step_dir"], errors="coerce")

    # Position after accepted step
    df["step_pos"] = pd.to_numeric(df["step_pos"], errors="coerce")

    # Optional source field
    if "step_src" in motor_dict:
        n = min(len(df), len(motor_dict["step_src"]))
        df["step_src"] = list(motor_dict["step_src"][:n])

    # ------------------------------------------------------------
    # Compute previous position estimate
    #
    # Example:
    # step_pos = 9
    # step_dir = -1
    #
    # then previous position was:
    # 9 - (-1) = 10
    # ------------------------------------------------------------
    df["prev_pos_est"] = df["step_pos"] - df["step_dir"]

    # Distance to zero before and after accepted step
    df["distance_before"] = np.abs(df["prev_pos_est"])
    df["distance_after"] = np.abs(df["step_pos"])

    # Step evaluation
    df["step_toward_zero"] = (
        df["distance_after"] < df["distance_before"]
    )

    df["step_away_from_zero"] = (
        df["distance_after"] > df["distance_before"]
    )

    # ------------------------------------------------------------
    # Debug prints
    # ------------------------------------------------------------
    print(
        df[
            [
                "step_t",
                "step_dir_raw",
                "step_dir",
                "step_pos",
                "prev_pos_est",
                "distance_before",
                "distance_after",
                "step_toward_zero",
            ]
        ].head(30)
    )

    print("\nstep_dir_raw counts:")
    print(df["step_dir_raw"].value_counts(dropna=False))

    print("\nstep_dir counts:")
    print(df["step_dir"].value_counts(dropna=False))

    print("\nstep_toward_zero counts:")
    print(df["step_toward_zero"].value_counts(dropna=False))

    return df


def build_trial_level_table(trial_df, trial_end_df=None):
    if trial_df.empty or "counter" not in trial_df.columns:
        return pd.DataFrame()

    df = trial_df.copy()
    df = df[df["counter"] > 0].copy()

    if df.empty:
        return pd.DataFrame()

    grouped = df.groupby("counter", dropna=False)

    result = pd.DataFrame({
        "trial": grouped.size().index,
        "n_viz_rows": grouped.size().values,
    })

    result["first_t"] = grouped["t"].first().values
    result["last_t"] = grouped["t"].last().values
    result["duration_s_log"] = (
        pd.to_datetime(result["last_t"], errors="coerce") -
        pd.to_datetime(result["first_t"], errors="coerce")
    ).dt.total_seconds()

    result["start_state"] = grouped["state"].first().values
    result["end_state_last_tick"] = grouped["state"].last().values

    # Random start side is the first target_pos seen for that trial,
    # normally during POSITIONING before ACTIVE starts.
    result["start_target"] = grouped["target_pos"].first().values

    result["max_abs_pos"] = grouped["pos"].apply(
        lambda x: np.max(np.abs(pd.to_numeric(x, errors="coerce")))
    ).values

    result["any_lick"] = grouped["lick_detected"].apply(
        lambda x: pd.to_numeric(x, errors="coerce").fillna(0).max()
    ).values

    result["any_reward_delivered"] = grouped["reward_delivered"].apply(
        lambda x: pd.to_numeric(x, errors="coerce").fillna(0).max()
    ).values

    result["mean_abs_decision"] = grouped["decision"].apply(
        lambda x: pd.to_numeric(x, errors="coerce").abs().mean()
    ).values

    result["fraction_nonzero_decision"] = grouped["decision"].apply(
        lambda x: (pd.to_numeric(x, errors="coerce").fillna(0) != 0).mean()
    ).values

    # ACTIVE-specific fields from viz rows
    active_metrics = []
    for trial_id, sub in grouped:
        active = sub[sub["state"] == "ACTIVE"].copy()
        if active.empty:
            active_metrics.append({
                "active_first_t": pd.NaT,
                "active_last_t": pd.NaT,
                "active_duration_s_log": np.nan,
                "active_start_pos": np.nan,
                "active_end_pos": np.nan,
                "active_start_distance_to_zero": np.nan,
                "active_end_distance_to_zero": np.nan,
                "active_net_progress_to_zero_viz": np.nan,
                "active_min_abs_pos": np.nan,
                "active_mean_abs_decision": np.nan,
                "active_fraction_nonzero_decision": np.nan,
            })
            continue

        active_first_t = active["t"].min()
        active_last_t = active["t"].max()
        active_start_pos = pd.to_numeric(active["pos"], errors="coerce").iloc[0]
        active_end_pos = pd.to_numeric(active["pos"], errors="coerce").iloc[-1]

        active_metrics.append({
            "active_first_t": active_first_t,
            "active_last_t": active_last_t,
            "active_duration_s_log": (
                (active_last_t - active_first_t).total_seconds()
                if pd.notna(active_first_t) and pd.notna(active_last_t)
                else np.nan
            ),
            "active_start_pos": active_start_pos,
            "active_end_pos": active_end_pos,
            "active_start_distance_to_zero": abs(active_start_pos),
            "active_end_distance_to_zero": abs(active_end_pos),
            "active_net_progress_to_zero_viz": abs(active_start_pos) - abs(active_end_pos),
            "active_min_abs_pos": pd.to_numeric(active["pos"], errors="coerce").abs().min(),
            "active_mean_abs_decision": pd.to_numeric(active["decision"], errors="coerce").abs().mean(),
            "active_fraction_nonzero_decision": (
                pd.to_numeric(active["decision"], errors="coerce").fillna(0) != 0
            ).mean(),
        })

    result = pd.concat([result.reset_index(drop=True), pd.DataFrame(active_metrics)], axis=1)

    if trial_end_df is not None and not trial_end_df.empty:
        te = trial_end_df.rename(columns={"end_counter": "trial"}).copy()
        te = te.drop_duplicates(subset=["trial"], keep="last")
        result = result.merge(te[["trial", "end_t", "end_reason"]], on="trial", how="left")
        result["success"] = result["end_reason"].astype(str).str.startswith("SUCCESS", na=False)

    return result.sort_values("trial").reset_index(drop=True)


def add_active_step_metrics_to_trials(trial_level, trial_df, step_df):
    if trial_level.empty or trial_df.empty or step_df.empty:
        return trial_level

    out = trial_level.copy()
    metrics = []

    trial_df = trial_df.copy()
    trial_df["t"] = pd.to_datetime(trial_df["t"], errors="coerce")
    trial_df["target_pos"] = pd.to_numeric(trial_df["target_pos"], errors="coerce")

    for _, row in out.iterrows():
        active_first_t = row.get("active_first_t", pd.NaT)
        active_last_t = row.get("active_last_t", pd.NaT)

        if pd.isna(active_first_t) or pd.isna(active_last_t):
            metrics.append(_empty_step_metrics())
            continue

        active_rows = trial_df[
            (trial_df["t"] >= active_first_t) &
            (trial_df["t"] <= active_last_t) &
            (trial_df["state"] == "ACTIVE")
        ].copy()

        s = step_df[
            (step_df["step_t"] >= active_first_t) &
            (step_df["step_t"] <= active_last_t)
        ].copy()

        if s.empty or active_rows.empty:
            metrics.append(_empty_step_metrics())
            continue

        s = s.sort_values("step_t")
        active_targets = active_rows[["t", "target_pos"]].dropna().sort_values("t")

        s = pd.merge_asof(
            s,
            active_targets,
            left_on="step_t",
            right_on="t",
            direction="nearest"
        )

        prev_pos = s["step_pos"] - s["step_dir"]

        target_delta_before = s["target_pos"] - prev_pos
        expected_dir = np.sign(target_delta_before)

        valid = expected_dir != 0

        step_toward_target = (s["step_dir"] == expected_dir) & valid
        step_away_from_target = (s["step_dir"] == -expected_dir) & valid

        s = s.sort_values("step_t").copy()

        # Use actual accepted position changes instead of F/B labels
        positions = pd.to_numeric(s["step_pos"], errors="coerce").to_numpy()

        if len(positions) < 2:
            metrics.append(_empty_step_metrics())
            continue

        prev_positions = positions[:-1]
        new_positions = positions[1:]

        dist_before = np.abs(prev_positions)
        dist_after = np.abs(new_positions)

        toward_zero = dist_after < dist_before
        away_from_zero = dist_after > dist_before

        steps_total = len(toward_zero)
        steps_toward_zero = int(toward_zero.sum())
        steps_away_from_zero = int(away_from_zero.sum())

        start_distance = float(dist_before[0])
        end_distance = float(dist_after[-1])
        net_progress = start_distance - end_distance
        path_eff = start_distance / steps_total if steps_total > 0 else np.nan

        metrics.append({
            "steps_total_active": steps_total,
            "steps_toward_zero_active": steps_toward_zero,
            "steps_away_from_zero_active": steps_away_from_zero,
            "fraction_toward_zero_active": steps_toward_zero / steps_total if steps_total > 0 else np.nan,
            "start_distance_to_zero_active": start_distance,
            "end_distance_to_zero_active": end_distance,
            "net_progress_to_zero_active": net_progress,
            "path_efficiency_active": path_eff,
        })

    return pd.concat([out.reset_index(drop=True), pd.DataFrame(metrics)], axis=1)


def _empty_step_metrics():
    return {
        "steps_total_active": 0,
        "steps_toward_zero_active": 0,
        "steps_away_from_zero_active": 0,
        "fraction_toward_zero_active": np.nan,
        "start_distance_to_zero_active": np.nan,
        "end_distance_to_zero_active": np.nan,
        "net_progress_to_zero_active": np.nan,
        "path_efficiency_active": np.nan,
    }


def summarize_trials(trial_df, trial_end_df, trial_level, step_df):
    summary = {}

    if not trial_df.empty:
        summary["n_viz_rows"] = len(trial_df)
        summary["n_trials_seen_in_viz"] = int(pd.to_numeric(trial_df["counter"], errors="coerce").max())
        summary["state_counts"] = trial_df["state"].value_counts(dropna=False).to_dict()
        summary["reward_delivered_rows"] = int(pd.to_numeric(trial_df["reward_delivered"], errors="coerce").fillna(0).sum())
        summary["lick_detected_rows"] = int(pd.to_numeric(trial_df["lick_detected"], errors="coerce").fillna(0).sum())

    if not trial_end_df.empty and "end_reason" in trial_end_df.columns:
        summary["trial_end_reason_counts"] = trial_end_df["end_reason"].value_counts(dropna=False).to_dict()

    if not step_df.empty:
        summary["n_step_events"] = len(step_df)
        summary["n_steps_toward_zero"] = int(step_df["step_toward_zero"].sum())
        summary["n_steps_away_from_zero"] = int(step_df["step_away_from_zero"].sum())

    if not trial_level.empty:
        summary["n_trials_trial_level"] = len(trial_level)

        if "success" in trial_level.columns:
            succ = pd.Series(trial_level["success"]).fillna(False)
            summary["n_successful_trials"] = int(succ.sum())
            summary["success_rate"] = float(succ.mean())

        for col in [
            "duration_s_log",
            "active_duration_s_log",
            "fraction_toward_zero_active",
            "path_efficiency_active",
            "net_progress_to_zero_active",
            "steps_total_active",
            "steps_toward_zero_active",
            "steps_away_from_zero_active",
            "active_mean_abs_decision",
            "active_fraction_nonzero_decision",
        ]:
            if col in trial_level.columns:
                vals = pd.to_numeric(trial_level[col], errors="coerce").dropna()
                if len(vals):
                    summary[f"mean_{col}"] = float(vals.mean())

    return summary


def summarize_by_start_side(trial_level):
    if trial_level.empty or "start_target" not in trial_level.columns:
        return {}

    df = trial_level.copy()
    df["start_target"] = pd.to_numeric(df["start_target"], errors="coerce")

    pos = df[df["start_target"] > 0].copy()
    neg = df[df["start_target"] < 0].copy()

    def side_stats(subdf, label):
        out = {f"{label}_side_trial_count": len(subdf)}
        if len(subdf) == 0:
            return out

        if "success" in subdf.columns:
            succ = pd.Series(subdf["success"]).fillna(False)
            out[f"{label}_side_success_count"] = int(succ.sum())
            out[f"{label}_side_success_rate"] = float(succ.mean())

        for col, name in [
            ("fraction_toward_zero_active", "directional_accuracy_active"),
            ("net_progress_to_zero_active", "net_progress_active"),
            ("path_efficiency_active", "path_efficiency_active"),
            ("steps_total_active", "steps_total_active"),
            ("active_duration_s_log", "active_duration_s"),
            ("active_mean_abs_decision", "mean_abs_decision"),
        ]:
            if col in subdf.columns:
                vals = pd.to_numeric(subdf[col], errors="coerce").dropna()
                if len(vals):
                    out[f"{label}_side_{name}"] = float(vals.mean())

        return out

    summary = {}
    summary.update(side_stats(pos, "positive"))
    summary.update(side_stats(neg, "negative"))
    return summary


def summarize_early_late_by_side(trial_level):
    if trial_level.empty or "start_target" not in trial_level.columns or "trial" not in trial_level.columns:
        return {}

    df = trial_level.copy()
    df["start_target"] = pd.to_numeric(df["start_target"], errors="coerce")
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df = df.sort_values("trial").reset_index(drop=True)

    split_idx = len(df) // 2
    blocks = {
        "early": df.iloc[:split_idx].copy(),
        "late": df.iloc[split_idx:].copy(),
    }

    summary = {}
    for block_label, block_df in blocks.items():
        for side_label, side_df in {
            "positive_side": block_df[block_df["start_target"] > 0].copy(),
            "negative_side": block_df[block_df["start_target"] < 0].copy(),
        }.items():
            summary[f"{block_label}_{side_label}_trial_count"] = len(side_df)
            if len(side_df) and "success" in side_df.columns:
                succ = pd.Series(side_df["success"]).fillna(False)
                summary[f"{block_label}_{side_label}_success_count"] = int(succ.sum())
                summary[f"{block_label}_{side_label}_success_rate"] = float(succ.mean())

    return summary


def build_position_summary_table(trial_level):
    if trial_level.empty or "start_target" not in trial_level.columns:
        return pd.DataFrame()

    df = trial_level.copy()
    df["start_target"] = pd.to_numeric(df["start_target"], errors="coerce")
    df = df.dropna(subset=["start_target"]).copy()
    df["start_target"] = df["start_target"].astype(int)

    if "success" in df.columns:
        df["success"] = df["success"].fillna(False).astype(bool)

    numeric_cols = [
        "duration_s_log",
        "active_duration_s_log",
        "fraction_toward_zero_active",
        "net_progress_to_zero_active",
        "path_efficiency_active",
        "steps_total_active",
        "steps_toward_zero_active",
        "steps_away_from_zero_active",
        "start_distance_to_zero_active",
        "end_distance_to_zero_active",
        "active_mean_abs_decision",
        "active_fraction_nonzero_decision",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    rows = []
    for pos in sorted(df["start_target"].unique()):
        sub = df[df["start_target"] == pos].copy()
        succ = sub[sub["success"] == True].copy() if "success" in sub.columns else pd.DataFrame()

        row = {
            "start_position": pos,
            "absolute_start_position": abs(pos),
            "n_trials": len(sub),
            "n_successful_trials": int(sub["success"].sum()) if "success" in sub.columns else np.nan,
            "success_rate": float(sub["success"].mean()) if "success" in sub.columns else np.nan,
            "n_failed_trials": int((~sub["success"]).sum()) if "success" in sub.columns else np.nan,
            "timeout_rate": float((~sub["success"]).mean()) if "success" in sub.columns else np.nan,
        }

        for col in numeric_cols:
            if col in sub.columns:
                row[f"mean_{col}"] = sub[col].mean()
                row[f"median_{col}"] = sub[col].median()

        if not succ.empty:
            for col in numeric_cols:
                if col in succ.columns:
                    row[f"mean_success_{col}"] = succ[col].mean()

        rows.append(row)

    return pd.DataFrame(rows).sort_values("start_position").reset_index(drop=True)


def build_neural_summary_tables(data):
    firing_rate = np.asarray(data.get("firing_rate", np.empty((0, 0))))
    thr_hi = np.asarray(data.get("thr_hi_hist", np.empty((0, 0))))
    thr_lo = np.asarray(data.get("thr_lo_hist", np.empty((0, 0))))
    timestamps = data.get("timestamps", np.array([]))

    fr_df = pd.DataFrame()
    if firing_rate.size and firing_rate.ndim == 2:
        fr_df = pd.DataFrame(firing_rate, columns=[f"fr_ch{ch}" for ch in range(firing_rate.shape[1])])
        if len(timestamps) == len(fr_df):
            fr_df.insert(0, "t", pd.to_datetime(timestamps, errors="coerce"))

    threshold_df = pd.DataFrame()
    if thr_hi.size and thr_hi.ndim == 2 and thr_lo.size and thr_lo.ndim == 2:
        cols = {}
        for ch in range(thr_hi.shape[1]):
            cols[f"thr_hi_ch{ch}"] = thr_hi[:, ch]
            cols[f"thr_lo_ch{ch}"] = thr_lo[:, ch]
        threshold_df = pd.DataFrame(cols)
        if len(timestamps) == len(threshold_df):
            threshold_df.insert(0, "t", pd.to_datetime(timestamps, errors="coerce"))

    channel_summary = pd.DataFrame()
    if not fr_df.empty:
        rows = []
        for ch in range(firing_rate.shape[1]):
            vals = pd.to_numeric(fr_df[f"fr_ch{ch}"], errors="coerce").dropna()
            if len(vals):
                rows.append({
                    "channel_index": ch,
                    "mean_fr": vals.mean(),
                    "median_fr": vals.median(),
                    "std_fr": vals.std(),
                    "min_fr": vals.min(),
                    "max_fr": vals.max(),
                })
        channel_summary = pd.DataFrame(rows)

    return fr_df, threshold_df, channel_summary


def save_text_summary(path, meta, run, high_summary, trial_level):
    with open(path, "w", encoding="utf-8") as f:
        f.write("LA / BMI HDF5 ANALYSIS SUMMARY\n")
        f.write("=" * 50 + "\n\n")

        f.write("META\n")
        f.write("-" * 20 + "\n")
        for k, v in meta.items():
            f.write(f"{k}: {v}\n")

        if run:
            f.write("\nRUN\n")
            f.write("-" * 20 + "\n")
            for k, v in run.items():
                f.write(f"{k}: {v}\n")

        f.write("\nHIGH-LEVEL SUMMARY\n")
        f.write("-" * 20 + "\n")
        for k, v in high_summary.items():
            f.write(f"{k}: {v}\n")

        if trial_level.empty:
            return

        f.write("\nTRIAL-LEVEL SUMMARY\n")
        f.write("-" * 20 + "\n")
        f.write(f"Number of trials: {len(trial_level)}\n")

        if "success" in trial_level.columns:
            succ = pd.Series(trial_level["success"]).fillna(False)
            f.write(f"Successful trials: {int(succ.sum())}\n")
            f.write(f"Failed trials: {int((~succ).sum())}\n")
            f.write(f"Success rate: {succ.mean():.3f}\n")

        def write_mean_median(label, col, unit=""):
            if col not in trial_level.columns:
                return
            vals = pd.to_numeric(trial_level[col], errors="coerce").dropna()
            if len(vals):
                suffix = f" {unit}" if unit else ""
                f.write(f"{label} mean: {vals.mean():.3f}{suffix}\n")
                f.write(f"{label} median: {vals.median():.3f}{suffix}\n")

        write_mean_median("Total trial duration", "duration_s_log", "s")
        write_mean_median("ACTIVE duration", "active_duration_s_log", "s")
        write_mean_median("Directional accuracy during ACTIVE", "fraction_toward_zero_active")
        write_mean_median("Path efficiency during ACTIVE", "path_efficiency_active")
        write_mean_median("Net progress to zero during ACTIVE", "net_progress_to_zero_active")
        write_mean_median("Steps during ACTIVE", "steps_total_active")
        write_mean_median("Mean absolute BMI decision during ACTIVE", "active_mean_abs_decision")
        write_mean_median("Fraction nonzero BMI decision during ACTIVE", "active_fraction_nonzero_decision")

        if "start_target" in trial_level.columns:
            f.write("\nPER-SIDE SUMMARY\n")
            f.write("-" * 20 + "\n")
            df_side = trial_level.copy()
            df_side["start_target"] = pd.to_numeric(df_side["start_target"], errors="coerce")

            for label, subdf in [
                ("Positive start side", df_side[df_side["start_target"] > 0].copy()),
                ("Negative start side", df_side[df_side["start_target"] < 0].copy()),
            ]:
                f.write(f"{label}\n")
                f.write(f"  Number of trials: {len(subdf)}\n")

                if len(subdf) > 0 and "success" in subdf.columns:
                    succ = pd.Series(subdf["success"]).fillna(False)
                    f.write(f"  Successful trials: {int(succ.sum())}\n")
                    f.write(f"  Success rate: {succ.mean():.3f}\n")

                for col, text in [
                    ("fraction_toward_zero_active", "Directional accuracy during ACTIVE"),
                    ("net_progress_to_zero_active", "Net progress to zero during ACTIVE"),
                    ("path_efficiency_active", "Path efficiency during ACTIVE"),
                    ("steps_total_active", "Average number of ACTIVE steps"),
                    ("active_duration_s_log", "Average ACTIVE duration"),
                    ("active_mean_abs_decision", "Mean absolute BMI decision"),
                ]:
                    if col in subdf.columns:
                        vals = pd.to_numeric(subdf[col], errors="coerce").dropna()
                        if len(vals):
                            f.write(f"  {text}: {vals.mean():.3f}\n")
                f.write("\n")


def save_excel_summary(outdir, trial_level, trial_df=None, trial_end_df=None, step_df=None,
                       fr_df=None, threshold_df=None, channel_summary=None):
    excel_path = os.path.join(outdir, "analysis_tables.xlsx")
    position_summary = build_position_summary_table(trial_level)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        if trial_level is not None and not trial_level.empty:
            trial_level.to_excel(writer, sheet_name="trial_level_summary", index=False)

        if position_summary is not None and not position_summary.empty:
            position_summary.to_excel(writer, sheet_name="position_summary", index=False)

        if trial_df is not None and not trial_df.empty:
            trial_df.to_excel(writer, sheet_name="trial_rows_from_viz", index=False)

        if trial_end_df is not None and not trial_end_df.empty:
            trial_end_df.to_excel(writer, sheet_name="trial_end_rows", index=False)

        if step_df is not None and not step_df.empty:
            step_df.to_excel(writer, sheet_name="step_rows", index=False)

        if channel_summary is not None and not channel_summary.empty:
            channel_summary.to_excel(writer, sheet_name="neural_channel_summary", index=False)

        if fr_df is not None and not fr_df.empty:
            fr_df.to_excel(writer, sheet_name="firing_rate_rows", index=False)

        if threshold_df is not None and not threshold_df.empty:
            threshold_df.to_excel(writer, sheet_name="threshold_rows", index=False)

    return excel_path


# ============================================================
# PLOTS
# ============================================================

def plot_trial_outcomes(trial_level, outdir):
    if trial_level.empty or "trial" not in trial_level.columns or "success" not in trial_level.columns:
        return

    y = pd.Series(trial_level["success"]).fillna(False).astype(float)

    plt.figure(figsize=(10, 4))
    plt.plot(trial_level["trial"], y, marker="o", linestyle="-")
    plt.yticks([0, 1], ["fail", "success"])
    plt.xlabel("Trial")
    plt.ylabel("Outcome")
    plt.title("Trial outcomes over time")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "trial_outcomes.png"), dpi=150)
    plt.close()


def plot_trial_durations(trial_level, outdir):
    if trial_level.empty or "duration_s_log" not in trial_level.columns:
        return

    vals = pd.to_numeric(trial_level["duration_s_log"], errors="coerce").dropna()
    if len(vals) == 0:
        return

    plt.figure(figsize=(8, 4))
    plt.hist(vals, bins=min(30, max(5, len(vals) // 2)))
    plt.xlabel("Duration (s)")
    plt.ylabel("Count")
    plt.title("Distribution of logged trial durations")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "trial_duration_hist.png"), dpi=150)
    plt.close()


def plot_active_durations(trial_level, outdir):
    if trial_level.empty or "active_duration_s_log" not in trial_level.columns:
        return

    vals = pd.to_numeric(trial_level["active_duration_s_log"], errors="coerce").dropna()
    if len(vals) == 0:
        return

    plt.figure(figsize=(8, 4))
    plt.hist(vals, bins=min(30, max(5, len(vals) // 2)))
    plt.xlabel("ACTIVE duration (s)")
    plt.ylabel("Count")
    plt.title("Distribution of ACTIVE phase durations")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "active_duration_hist.png"), dpi=150)
    plt.close()


def plot_motor_trace(trial_df, motor, outdir):
    plt.figure(figsize=(12, 4))

    if not trial_df.empty and "t" in trial_df.columns and "pos" in trial_df.columns:
        x = np.arange(len(trial_df))
        plt.plot(x, pd.to_numeric(trial_df["pos"], errors="coerce"))
        plt.xlabel("Viz sample index")
    elif "sampled_position" in motor and len(motor["sampled_position"]) > 0:
        pos = np.asarray(motor["sampled_position"])
        x = np.arange(len(pos))
        plt.plot(x, pos)
        plt.xlabel("Sample index")
    else:
        plt.close()
        return

    plt.ylabel("Motor position")
    plt.title("Motor position trace")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "motor_position_trace.png"), dpi=150)
    plt.close()


def plot_start_target_distribution(trial_level, outdir):
    if trial_level.empty or "start_target" not in trial_level.columns:
        return

    vals = pd.to_numeric(trial_level["start_target"], errors="coerce").dropna()
    if len(vals) == 0:
        return

    plt.figure(figsize=(8, 4))
    plt.hist(vals, bins=min(20, max(1, len(np.unique(vals)))))
    plt.xlabel("Start target / start side position")
    plt.ylabel("Count")
    plt.title("Distribution of random start positions")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "start_target_distribution.png"), dpi=150)
    plt.close()


def plot_lick_and_reward_by_trial(trial_level, outdir):
    needed = {"trial", "any_lick", "any_reward_delivered"}
    if trial_level.empty or not needed.issubset(trial_level.columns):
        return

    plt.figure(figsize=(10, 4))
    plt.plot(
        trial_level["trial"],
        pd.to_numeric(trial_level["any_lick"], errors="coerce").fillna(0),
        marker="o",
        linestyle="-",
        label="lick"
    )
    plt.plot(
        trial_level["trial"],
        pd.to_numeric(trial_level["any_reward_delivered"], errors="coerce").fillna(0),
        marker="o",
        linestyle="-",
        label="reward delivered"
    )
    plt.yticks([0, 1], ["no", "yes"])
    plt.xlabel("Trial")
    plt.ylabel("Occurred")
    plt.title("Licks and reward delivery by trial")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "lick_reward_by_trial.png"), dpi=150)
    plt.close()


def plot_directional_accuracy_by_trial(trial_level, outdir):
    needed = {"trial", "fraction_toward_zero_active"}
    if trial_level.empty or not needed.issubset(trial_level.columns):
        return

    df = trial_level.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["fraction_toward_zero_active"] = pd.to_numeric(df["fraction_toward_zero_active"], errors="coerce")
    df = df.dropna(subset=["trial", "fraction_toward_zero_active"]).sort_values("trial")

    if len(df) == 0:
        return

    plt.figure(figsize=(10, 4))
    plt.plot(df["trial"], df["fraction_toward_zero_active"], marker="o", linestyle="-")
    plt.axhline(0.5, linestyle="--")
    plt.xlabel("Trial number")
    plt.ylabel("Directional accuracy")
    plt.title("Directional accuracy during ACTIVE by trial")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "directional_accuracy_by_trial.png"), dpi=150)
    plt.close()


def plot_net_progress_by_trial(trial_level, outdir):
    needed = {"trial", "net_progress_to_zero_active"}
    if trial_level.empty or not needed.issubset(trial_level.columns):
        return

    df = trial_level.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["net_progress_to_zero_active"] = pd.to_numeric(df["net_progress_to_zero_active"], errors="coerce")
    df = df.dropna(subset=["trial", "net_progress_to_zero_active"]).sort_values("trial")

    if len(df) == 0:
        return

    plt.figure(figsize=(10, 4))
    plt.plot(df["trial"], df["net_progress_to_zero_active"], marker="o", linestyle="-")
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("Trial number")
    plt.ylabel("Net progress toward zero")
    plt.title("Net progress during ACTIVE by trial")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "net_progress_by_trial.png"), dpi=150)
    plt.close()


def plot_bmi_decision_by_trial(trial_level, outdir):
    needed = {"trial", "active_mean_abs_decision", "active_fraction_nonzero_decision"}
    if trial_level.empty or not needed.issubset(trial_level.columns):
        return

    df = trial_level.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["active_mean_abs_decision"] = pd.to_numeric(df["active_mean_abs_decision"], errors="coerce")
    df["active_fraction_nonzero_decision"] = pd.to_numeric(df["active_fraction_nonzero_decision"], errors="coerce")
    df = df.dropna(subset=["trial"])

    if len(df) == 0:
        return

    plt.figure(figsize=(10, 4))
    plt.plot(df["trial"], df["active_mean_abs_decision"], marker="o", linestyle="-", label="mean |decision|")
    plt.plot(df["trial"], df["active_fraction_nonzero_decision"], marker="o", linestyle="-", label="fraction nonzero decision")
    plt.xlabel("Trial number")
    plt.ylabel("Decision metric")
    plt.title("BMI decision strength during ACTIVE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "bmi_decision_by_trial.png"), dpi=150)
    plt.close()


def plot_active_position_trajectories(trial_df, outdir, max_trials=30):
    if trial_df.empty or not {"counter", "state", "pos"}.issubset(trial_df.columns):
        return

    active = trial_df[(trial_df["counter"] > 0) & (trial_df["state"] == "ACTIVE")].copy()
    if active.empty:
        return

    trials = sorted(active["counter"].dropna().unique())[:max_trials]

    plt.figure(figsize=(10, 5))
    for tr in trials:
        sub = active[active["counter"] == tr].copy()
        y = pd.to_numeric(sub["pos"], errors="coerce").reset_index(drop=True)
        plt.plot(np.arange(len(y)), y, alpha=0.7)

    plt.axhline(0, linestyle="--")
    plt.xlabel("ACTIVE viz sample index within trial")
    plt.ylabel("Motor position")
    plt.title(f"ACTIVE position trajectories, first {len(trials)} trials")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "active_position_trajectories.png"), dpi=150)
    plt.close()


def plot_firing_rates(fr_df, outdir):
    if fr_df is None or fr_df.empty:
        return

    fr_cols = [c for c in fr_df.columns if c.startswith("fr_ch")]
    if not fr_cols:
        return

    x = np.arange(len(fr_df))

    plt.figure(figsize=(12, 4))
    for col in fr_cols:
        plt.plot(x, pd.to_numeric(fr_df[col], errors="coerce"), label=col)
    plt.xlabel("Firing-rate sample index")
    plt.ylabel("Firing rate / EMA firing rate")
    plt.title("Firing-rate history")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "firing_rate_history.png"), dpi=150)
    plt.close()


def main(h5_path):
    base = os.path.splitext(os.path.basename(h5_path))[0]
    outdir = os.path.join(os.path.dirname(h5_path), f"{base}_LA_analysis")
    os.makedirs(outdir, exist_ok=True)

    data = load_h5(h5_path)

    trial_df = build_trial_rows_from_viz(data["viz"])
    trial_end_df = extract_trial_end_df(data["trial_raw"])
    step_df = extract_step_df(data["motor"])

    trial_level = build_trial_level_table(trial_df, trial_end_df)
    trial_level = add_active_step_metrics_to_trials(trial_level, trial_df, step_df)

    fr_df, threshold_df, channel_summary = build_neural_summary_tables(data)

    high_summary = summarize_trials(trial_df, trial_end_df, trial_level, step_df)
    high_summary.update(summarize_by_start_side(trial_level))
    high_summary.update(summarize_early_late_by_side(trial_level))

    # CSV outputs
    if not trial_df.empty:
        trial_df.to_csv(os.path.join(outdir, "trial_rows_from_viz.csv"), index=False)
    if not trial_end_df.empty:
        trial_end_df.to_csv(os.path.join(outdir, "trial_end_rows.csv"), index=False)
    if not trial_level.empty:
        trial_level.to_csv(os.path.join(outdir, "trial_level_summary.csv"), index=False)
    if not step_df.empty:
        step_df.to_csv(os.path.join(outdir, "step_rows.csv"), index=False)
    if not channel_summary.empty:
        channel_summary.to_csv(os.path.join(outdir, "neural_channel_summary.csv"), index=False)

    excel_path = save_excel_summary(
        outdir,
        trial_level=trial_level,
        trial_df=trial_df,
        trial_end_df=trial_end_df,
        step_df=step_df,
        fr_df=fr_df,
        threshold_df=threshold_df,
        channel_summary=channel_summary,
    )

    save_text_summary(
        os.path.join(outdir, "summary.txt"),
        data["meta"],
        data["run"],
        high_summary,
        trial_level,
    )

    # Plots
    plot_trial_outcomes(trial_level, outdir)
    plot_trial_durations(trial_level, outdir)
    plot_active_durations(trial_level, outdir)
    plot_motor_trace(trial_df, data["motor"], outdir)
    plot_start_target_distribution(trial_level, outdir)
    plot_lick_and_reward_by_trial(trial_level, outdir)
    plot_directional_accuracy_by_trial(trial_level, outdir)
    plot_net_progress_by_trial(trial_level, outdir)
    plot_bmi_decision_by_trial(trial_level, outdir)
    plot_active_position_trajectories(trial_df, outdir)
    plot_firing_rates(fr_df, outdir)

    print(f"Analysis saved to: {outdir}")
    print("Files created:")
    print(f"Excel summary saved to: {excel_path}")
    for name in sorted(os.listdir(outdir)):
        print(" -", name)


if __name__ == "__main__":
    DEFAULT_H5 = (
        Path(os.getenv("NETWORK_STORAGE_PATH", "./data/network_storage"))
        / "la_results"
        / os.getenv("DEFAULT_H5_FILE", "example_recording.h5")
    )

    if len(sys.argv) >= 2:
        h5_path = sys.argv[1]
    else:
        h5_path = str(DEFAULT_H5)
        print(f"[INFO] No path argument provided, using default: {h5_path}")

    main(h5_path)