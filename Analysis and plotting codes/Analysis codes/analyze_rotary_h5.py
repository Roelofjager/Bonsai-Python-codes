import os
import sys
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def read_str_dataset(ds):
    arr = ds[()]
    if getattr(arr, "dtype", None) is not None and arr.dtype.kind in ("S", "O"):
        return np.array([x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in arr])
    return arr.astype(str)


def load_group_dict(g):
    out = {}
    for key in g.keys():
        if g[key].dtype.kind in ("S", "O"):
            out[key] = read_str_dataset(g[key])
        else:
            out[key] = g[key][()]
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

    unique_lengths = sorted(set(lengths.values()))
    if len(unique_lengths) == 1:
        return pd.DataFrame(d)

    common_len = max(set(lengths.values()), key=list(lengths.values()).count)
    kept = {k: v for k, v in d.items() if lengths[k] == common_len}
    dropped = {k: lengths[k] for k in d if lengths[k] != common_len}
    df = pd.DataFrame(kept)

    if dropped:
        print("[WARN] Dropped columns with mismatched lengths:", dropped)

    return df


def load_h5(path):
    out = {}
    with h5py.File(path, "r") as h5:
        out["meta"] = dict(h5["meta"].attrs.items()) if "meta" in h5 else {}

        trial_dict = load_group_dict(h5["trial"]) if "trial" in h5 else {}
        out["trial_raw"] = trial_dict
        out["trial"] = dict_to_df_same_length(trial_dict)

        out["motor"] = load_group_dict(h5["motor"]) if "motor" in h5 else {}
        out["debug"] = load_group_dict(h5["debug"]) if "debug" in h5 else {}
        out["bonsai"] = load_group_dict(h5["bonsai"]) if "bonsai" in h5 else {}

    return out


def summarize_trials(trial_df, trial_end_df, trial_level):
    summary = {}

    if not trial_df.empty:
        summary["n_trial_rows"] = len(trial_df)
        if "counter" in trial_df.columns:
            summary["n_trials_seen_in_rows"] = int(trial_df["counter"].max())
        if "state" in trial_df.columns:
            summary["state_counts"] = trial_df["state"].value_counts(dropna=False).to_dict()
        if "reward_delivered" in trial_df.columns:
            summary["reward_delivered_rows"] = int(
                pd.to_numeric(trial_df["reward_delivered"], errors="coerce").fillna(0).sum()
            )
        if "lick_detected" in trial_df.columns:
            summary["lick_detected_rows"] = int(
                pd.to_numeric(trial_df["lick_detected"], errors="coerce").fillna(0).sum()
            )

    if not trial_end_df.empty and "end_reason" in trial_end_df.columns:
        summary["trial_end_reason_counts"] = trial_end_df["end_reason"].value_counts(dropna=False).to_dict()

    if not trial_level.empty:
        summary["n_trials_trial_level"] = len(trial_level)

        if "success" in trial_level.columns:
            succ = pd.Series(trial_level["success"]).fillna(False)
            summary["n_successful_trials"] = int(succ.sum())
            summary["success_rate"] = float(succ.mean())

        for col in [
            "fraction_toward_zero_active",
            "path_efficiency_active",
            "net_progress_to_zero_active",
            "steps_total_active",
            "steps_toward_zero_active",
            "steps_away_from_zero_active",
        ]:
            if col in trial_level.columns:
                vals = pd.to_numeric(trial_level[col], errors="coerce").dropna()
                if len(vals):
                    summary[f"mean_{col}"] = float(vals.mean())

    return summary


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
    df["step_t"] = pd.to_datetime(df["step_t"], errors="coerce")
    df["step_dir"] = pd.to_numeric(df["step_dir"], errors="coerce")
    df["step_pos"] = pd.to_numeric(df["step_pos"], errors="coerce")

    if "step_src" in motor_dict:
        n = min(len(df), len(motor_dict["step_src"]))
        df["step_src"] = list(motor_dict["step_src"][:n])

    return df


def build_trial_level_table(trial_df, trial_end_df=None):
    if trial_df.empty or "counter" not in trial_df.columns:
        return pd.DataFrame()

    df = trial_df.copy()
    df = df[df["counter"] > 0].copy()

    if "t" in df.columns:
        df["t"] = pd.to_datetime(df["t"], errors="coerce")

    grouped = df.groupby("counter", dropna=False)

    result = pd.DataFrame({
        "trial": grouped.size().index,
        "n_ticks": grouped.size().values,
    })

    optional_first = ["state", "start_target", "active_target"]
    for col in optional_first:
        if col in df.columns:
            result[col if col != "state" else "start_state"] = grouped[col].first().values

    if "state" in df.columns:
        result["end_state_last_tick"] = grouped["state"].last().values

    if "pos" in df.columns:
        result["max_abs_pos"] = grouped["pos"].apply(
            lambda x: np.max(np.abs(pd.to_numeric(x, errors="coerce")))
        ).values

    if "lick_detected" in df.columns:
        result["any_lick"] = grouped["lick_detected"].apply(
            lambda x: pd.to_numeric(x, errors="coerce").fillna(0).max()
        ).values

    if "reward_delivered" in df.columns:
        result["any_reward_delivered"] = grouped["reward_delivered"].apply(
            lambda x: pd.to_numeric(x, errors="coerce").fillna(0).max()
        ).values

    if "t" in df.columns:
        result["first_t"] = grouped["t"].first().values
        result["last_t"] = grouped["t"].last().values
        result["duration_s_log"] = (result["last_t"] - result["first_t"]).dt.total_seconds()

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
    df = trial_df.copy()

    if "t" not in df.columns or "state" not in df.columns or "counter" not in df.columns:
        return out

    df["t"] = pd.to_datetime(df["t"], errors="coerce")
    df["counter"] = pd.to_numeric(df["counter"], errors="coerce")

    metrics = []

    for _, row in out.iterrows():
        trial_id = row["trial"]

        active_rows = df[(df["counter"] == trial_id) & (df["state"] == "ACTIVE")].copy()

        if active_rows.empty:
            metrics.append({
                "active_first_t": pd.NaT,
                "active_last_t": pd.NaT,
                "active_duration_s_log": np.nan,
                "steps_total_active": 0,
                "steps_toward_zero_active": 0,
                "steps_away_from_zero_active": 0,
                "fraction_toward_zero_active": np.nan,
                "start_distance_to_zero_active": np.nan,
                "end_distance_to_zero_active": np.nan,
                "net_progress_to_zero_active": np.nan,
                "path_efficiency_active": np.nan,
            })
            continue

        active_first_t = active_rows["t"].min()
        active_last_t = active_rows["t"].max()
        active_duration = (
            (active_last_t - active_first_t).total_seconds()
            if pd.notna(active_first_t) and pd.notna(active_last_t)
            else np.nan
        )

        s = step_df[(step_df["step_t"] >= active_first_t) & (step_df["step_t"] <= active_last_t)].copy()

        if s.empty:
            metrics.append({
                "active_first_t": active_first_t,
                "active_last_t": active_last_t,
                "active_duration_s_log": active_duration,
                "steps_total_active": 0,
                "steps_toward_zero_active": 0,
                "steps_away_from_zero_active": 0,
                "fraction_toward_zero_active": np.nan,
                "start_distance_to_zero_active": np.nan,
                "end_distance_to_zero_active": np.nan,
                "net_progress_to_zero_active": np.nan,
                "path_efficiency_active": np.nan,
            })
            continue

        prev_pos = s["step_pos"] - s["step_dir"]
        dist_before = np.abs(prev_pos)
        dist_after = np.abs(s["step_pos"])

        toward_zero = dist_after < dist_before
        away_from_zero = dist_after > dist_before

        steps_total = len(s)
        steps_toward_zero = int(toward_zero.sum())
        steps_away_from_zero = int(away_from_zero.sum())

        start_distance = float(dist_before.iloc[0]) if len(dist_before) > 0 else np.nan
        end_distance = float(dist_after.iloc[-1]) if len(dist_after) > 0 else np.nan
        net_progress = (
            start_distance - end_distance
            if pd.notna(start_distance) and pd.notna(end_distance)
            else np.nan
        )
        path_eff = (start_distance / steps_total) if steps_total > 0 else np.nan

        metrics.append({
            "active_first_t": active_first_t,
            "active_last_t": active_last_t,
            "active_duration_s_log": active_duration,
            "steps_total_active": steps_total,
            "steps_toward_zero_active": steps_toward_zero,
            "steps_away_from_zero_active": steps_away_from_zero,
            "fraction_toward_zero_active": steps_toward_zero / steps_total if steps_total > 0 else np.nan,
            "start_distance_to_zero_active": start_distance,
            "end_distance_to_zero_active": end_distance,
            "net_progress_to_zero_active": net_progress,
            "path_efficiency_active": path_eff,
        })

    metrics_df = pd.DataFrame(metrics)
    return pd.concat([out.reset_index(drop=True), metrics_df], axis=1)


def save_text_summary(path, meta, high_summary, trial_level):
    with open(path, "w", encoding="utf-8") as f:
        f.write("ROTARY ENCODER HDF5 ANALYSIS SUMMARY\n")
        f.write("=" * 50 + "\n\n")

        f.write("META\n")
        f.write("-" * 20 + "\n")
        for k, v in meta.items():
            f.write(f"{k}: {v}\n")

        f.write("\nHIGH-LEVEL SUMMARY\n")
        f.write("-" * 20 + "\n")
        for k, v in high_summary.items():
            f.write(f"{k}: {v}\n")

        f.write("\n")
        if not trial_level.empty:
            f.write("TRIAL-LEVEL SUMMARY\n")
            f.write("-" * 20 + "\n")
            f.write(f"Number of trials: {len(trial_level)}\n")

            if "success" in trial_level.columns:
                succ = pd.Series(trial_level["success"]).fillna(False)
                f.write(f"Successful trials: {int(succ.sum())}\n")
                f.write(f"Failed trials: {int((~succ).sum())}\n")
                f.write(f"Success rate: {succ.mean():.3f}\n")

            if "duration_s_log" in trial_level.columns:
                valid = pd.to_numeric(trial_level["duration_s_log"], errors="coerce").dropna()
                if len(valid):
                    f.write(f"Average total trial duration: {valid.mean():.3f} s\n")
                    f.write(f"Median total trial duration: {valid.median():.3f} s\n")

            if "active_duration_s_log" in trial_level.columns:
                valid = pd.to_numeric(trial_level["active_duration_s_log"], errors="coerce").dropna()
                if len(valid):
                    f.write(f"Average duration of ACTIVE phase: {valid.mean():.3f} s\n")
                    f.write(f"Median duration of ACTIVE phase: {valid.median():.3f} s\n")

            if "fraction_toward_zero_active" in trial_level.columns:
                valid = pd.to_numeric(trial_level["fraction_toward_zero_active"], errors="coerce").dropna()
                if len(valid):
                    f.write(
                        f"Directional accuracy during ACTIVE (fraction of steps toward target; 0.5 = random): {valid.mean():.3f}\n"
                    )

            if "path_efficiency_active" in trial_level.columns:
                valid = pd.to_numeric(trial_level["path_efficiency_active"], errors="coerce").dropna()
                if len(valid):
                    f.write(
                        f"Path efficiency during ACTIVE (minimum required steps / actual steps): {valid.mean():.3f}\n"
                    )

            if "net_progress_to_zero_active" in trial_level.columns:
                valid = pd.to_numeric(trial_level["net_progress_to_zero_active"], errors="coerce").dropna()
                if len(valid):
                    f.write(
                        f"Net movement toward target during ACTIVE (start distance - end distance; positive = closer): {valid.mean():.3f}\n"
                    )

            if "steps_total_active" in trial_level.columns:
                valid = pd.to_numeric(trial_level["steps_total_active"], errors="coerce").dropna()
                if len(valid):
                    f.write(
                        f"Average number of steps during ACTIVE phase: {valid.mean():.3f}\n"
                    )

            if "success" in trial_level.columns and "path_efficiency_active" in trial_level.columns:
                succ = trial_level[trial_level["success"] == True]
                valid = pd.to_numeric(succ["path_efficiency_active"], errors="coerce").dropna()
                if len(valid):
                    f.write(
                        f"Path efficiency during ACTIVE in successful trials: {valid.mean():.3f}\n"
                    )

            if "success" in trial_level.columns and "net_progress_to_zero_active" in trial_level.columns:
                succ = trial_level[trial_level["success"] == True]
                valid = pd.to_numeric(succ["net_progress_to_zero_active"], errors="coerce").dropna()
                if len(valid):
                    f.write(
                        f"Net movement toward target during ACTIVE in successful trials: {valid.mean():.3f}\n"
                    )

            if "success" in trial_level.columns and "steps_total_active" in trial_level.columns:
                succ = trial_level[trial_level["success"] == True]
                valid = pd.to_numeric(succ["steps_total_active"], errors="coerce").dropna()
                if len(valid):
                    f.write(
                        f"Average number of steps during ACTIVE in successful trials: {valid.mean():.3f}\n"
                    )


def plot_trial_outcomes(trial_level, outdir):
    if trial_level.empty or "trial" not in trial_level.columns or "success" not in trial_level.columns:
        return

    plt.figure(figsize=(10, 4))
    y = pd.Series(trial_level["success"]).fillna(False).astype(float)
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


def plot_motor_trace(motor, outdir):
    if "pos" not in motor or len(motor["pos"]) == 0:
        return

    pos = np.asarray(motor["pos"])
    x = np.arange(len(pos))

    plt.figure(figsize=(12, 4))
    plt.plot(x, pos)
    plt.xlabel("Position sample index")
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
    plt.xlabel("Start target")
    plt.ylabel("Count")
    plt.title("Distribution of start targets")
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


def main(h5_path):

    base = os.path.splitext(os.path.basename(h5_path))[0]
    outdir = os.path.join(os.path.dirname(h5_path), f"{base}_analysis")
    os.makedirs(outdir, exist_ok=True)

    data = load_h5(h5_path)
    trial_df = data["trial"]
    trial_end_df = extract_trial_end_df(data["trial_raw"])
    step_df = extract_step_df(data["motor"])

    trial_level = build_trial_level_table(trial_df, trial_end_df)
    trial_level = add_active_step_metrics_to_trials(trial_level, trial_df, step_df)
    high_summary = summarize_trials(trial_df, trial_end_df, trial_level)

    if not trial_df.empty:
        trial_df.to_csv(os.path.join(outdir, "trial_rows.csv"), index=False)
    if not trial_end_df.empty:
        trial_end_df.to_csv(os.path.join(outdir, "trial_end_rows.csv"), index=False)
    if not trial_level.empty:
        trial_level.to_csv(os.path.join(outdir, "trial_level_summary.csv"), index=False)
    if not step_df.empty:
        step_df.to_csv(os.path.join(outdir, "step_rows.csv"), index=False)

    save_text_summary(os.path.join(outdir, "summary.txt"), data["meta"], high_summary, trial_level)

    plot_trial_outcomes(trial_level, outdir)
    plot_trial_durations(trial_level, outdir)
    plot_motor_trace(data["motor"], outdir)
    plot_start_target_distribution(trial_level, outdir)
    plot_lick_and_reward_by_trial(trial_level, outdir)

    print(f"Analysis saved to: {outdir}")
    print("Files created:")
    for name in sorted(os.listdir(outdir)):
        print(" -", name)


if __name__ == "__main__":
    DEFAULT_H5 = (
        Path(os.getenv("MEP_DATA_PATH", "./data/mep_analysis"))
        / os.getenv("DEFAULT_H5_FILE", "example_recording.h5")
    )

    if len(sys.argv) >= 2:
        h5_path = sys.argv[1]
    else:
        h5_path = str(DEFAULT_H5)
        print(f"[INFO] No path argument provided, using default: {h5_path}")

    main(h5_path)