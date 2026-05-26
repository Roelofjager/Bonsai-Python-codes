import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import gaussian_kde


# ============================================================
# USER SETTINGS
# ============================================================

# FILE_PATHS = [
#     Path(r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_ChronicImplant_B1_Mouse_260519_Block1.h5"),
#     Path(r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_ChronicImplant_B1_Mouse_260519_Block2.h5"),
# ]

FILE_PATHS = [
    Path(r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\recording_data_26056_N1_BLOCK001.h5")
]

OUTPUT_DIR = FILE_PATHS[0].parent / "censored_random_baseline_analysis"

N_SIM_PER_START_POSITION = 1000
RANDOM_SEED = 42

MAX_TRIAL_DURATION_S = 45.0
MOVEMENT_STEP_DURATION_S = 1.0

# Choose "manual" or "empirical"
SIM_PROB_MODE = "manual"

# Used when SIM_PROB_MODE = "manual"
P_LEFT = 0.33
P_STAY = 0.34
P_RIGHT = 0.33

SAVE_OUTPUTS = True



# ============================================================
# BASIC HELPERS
# ============================================================

def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def load_h5_results(file_path):
    with h5py.File(file_path, "r") as h5:
        viz = h5["viz"]

        raw = {
            "timestamp": read_str_array(viz["timestamps"]),
            "trial": np.array(viz["trial_counter"]),
            "state": read_str_array(viz["trial_state"]),
            "motor_pos": np.array(viz["motor_pos"]),
            "target_pos": np.array(viz["target_pos"]),
        }

        if "cmd" in viz:
            raw["cmd"] = read_str_array(viz["cmd"])
        else:
            raw["cmd"] = np.array([""] * len(raw["trial"]))

        # Force all /viz arrays to the same length
        min_len = min(len(v) for v in raw.values())

        if len(set(len(v) for v in raw.values())) > 1:
            print(f"[WARNING] Unequal /viz lengths in {file_path.name}:")
            for k, v in raw.items():
                print(f"  {k}: {len(v)}")
            print(f"  Truncating all to shortest length: {min_len}")

        raw = {k: v[:min_len] for k, v in raw.items()}

        df = pd.DataFrame(raw)

        max_travel = int(h5["meta"].attrs.get("max_travel", 10)) if "max_travel" in h5["meta"].attrs else 10
        position_tolerance = float(h5["meta"].attrs.get("position_tolerance", 0.0))

        if "trial" in h5:
            end_df = pd.DataFrame({
                "trial": np.array(h5["trial"]["end_counter"]),
                "reason": read_str_array(h5["trial"]["end_reason"]),
                "end_t": read_str_array(h5["trial"]["end_t"]) if "end_t" in h5["trial"] else np.array([""] * len(h5["trial"]["end_counter"])),
            })
        else:
            end_df = pd.DataFrame(columns=["trial", "reason", "end_t"])

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    end_df["end_t"] = pd.to_datetime(end_df["end_t"], errors="coerce")

    return df, end_df, max_travel, position_tolerance


# ============================================================
# ACTUAL TRIAL EXTRACTION, CENSORED
# ============================================================

def extract_actual_trials_censored(df, end_df, position_tolerance):
    rows = []
    active_df = df[df["state"] == "ACTIVE"].copy()

    for trial, g in active_df.groupby("trial"):
        if trial == 0:
            continue

        g = g.sort_values("timestamp").reset_index(drop=True)

        start_pos = int(g["motor_pos"].iloc[0])
        n_active_samples = len(g)

        home_mask = np.abs(g["motor_pos"].values) <= position_tolerance
        success_from_position = bool(np.any(home_mask))

        if len(end_df) > 0 and trial in set(end_df["trial"]):
            end_row = end_df.loc[end_df["trial"] == trial].iloc[-1]
            end_reason = str(end_row["reason"])
            end_time = end_row["end_t"]
            success_from_log = end_reason.startswith("SUCCESS")
        else:
            end_reason = "UNKNOWN"
            end_time = pd.NaT
            success_from_log = False

        reached_home = success_from_position or success_from_log

        if success_from_position:
            first_home_idx = int(np.where(home_mask)[0][0])

            if pd.notna(g["timestamp"].iloc[0]) and pd.notna(g["timestamp"].iloc[first_home_idx]):
                time_to_home_s = (
                    g["timestamp"].iloc[first_home_idx] - g["timestamp"].iloc[0]
                ).total_seconds()
            else:
                time_to_home_s = np.nan

        elif success_from_log:
            first_home_idx = len(g) - 1

            if pd.notna(g["timestamp"].iloc[0]) and pd.notna(end_time):
                time_to_home_s = (
                    end_time - g["timestamp"].iloc[0]
                ).total_seconds()
            elif pd.notna(g["timestamp"].iloc[0]) and pd.notna(g["timestamp"].iloc[-1]):
                time_to_home_s = (
                    g["timestamp"].iloc[-1] - g["timestamp"].iloc[0]
                ).total_seconds()
            else:
                time_to_home_s = np.nan

        else:
            first_home_idx = np.nan
            time_to_home_s = MAX_TRIAL_DURATION_S

        if pd.isna(time_to_home_s):
            time_to_home_s = MAX_TRIAL_DURATION_S

        time_to_home_s = min(max(time_to_home_s, 0.0), MAX_TRIAL_DURATION_S)

        rows.append({
            "trial": int(trial),
            "start_pos": start_pos,
            "n_active_samples": n_active_samples,
            "reached_home": reached_home,
            "success_from_position": success_from_position,
            "success_from_log": success_from_log,
            "end_reason": end_reason,
            "steps_to_home": first_home_idx,
            "time_to_home_censored_s": time_to_home_s,
            "final_pos": int(g["motor_pos"].iloc[-1]),
            "abs_final_pos": abs(int(g["motor_pos"].iloc[-1])),
        })

    return pd.DataFrame(rows)

def load_and_extract_multiple_files(file_paths):
    all_trials = []
    all_dfs = []

    trial_offset = 0
    max_travel_values = []
    position_tolerance_values = []

    for block_idx, file_path in enumerate(file_paths, start=1):

        df, end_df, max_travel, position_tolerance = load_h5_results(file_path)

        trials = extract_actual_trials_censored(
            df=df,
            end_df=end_df,
            position_tolerance=position_tolerance,
        )

        # Only keep trials that actually ended
        trials = trials[
            trials["end_reason"].astype(str).ne("UNKNOWN")
        ].copy()

        if trials.empty:
            print(f"[WARNING] No finished trials found in: {file_path.name}")
            continue

        trials["file"] = file_path.name
        trials["block"] = block_idx
        trials["original_trial"] = trials["trial"]

        # Make global unique trial numbers
        trials["trial"] = trials["trial"] + trial_offset

        trial_offset = int(trials["trial"].max()) + 1

        df["file"] = file_path.name
        df["block"] = block_idx

        all_trials.append(trials)
        all_dfs.append(df)

        max_travel_values.append(max_travel)
        position_tolerance_values.append(position_tolerance)

        print(
            f"[LOAD] {file_path.name}: "
            f"{len(trials)} finished trials included"
        )

    if len(all_trials) == 0:
        raise RuntimeError("No finished trials found.")

    actual_trials = pd.concat(all_trials, ignore_index=True)
    combined_df = pd.concat(all_dfs, ignore_index=True)

    max_travel = max_travel_values[0]
    position_tolerance = position_tolerance_values[0]

    return combined_df, actual_trials, max_travel, position_tolerance


# ============================================================
# EMPIRICAL PROBABILITIES FROM EXPERIMENTAL COMMANDS
# ============================================================

def estimate_empirical_move_probabilities_from_experiment(df, movement_step_duration_s):
    active_df = df[df["state"] == "ACTIVE"].copy()
    active_df = active_df.dropna(subset=["timestamp"])

    movements = []

    for trial, g in active_df.groupby("trial"):
        if trial == 0:
            continue

        g = g.sort_values("timestamp").reset_index(drop=True)

        t0 = g["timestamp"].iloc[0]
        g["elapsed_s"] = (g["timestamp"] - t0).dt.total_seconds()
        g["movement_bin"] = np.floor(g["elapsed_s"] / movement_step_duration_s).astype(int)

        for _, b in g.groupby("movement_bin"):
            n_b = int(np.sum(b["cmd"] == "B"))
            n_f = int(np.sum(b["cmd"] == "F"))

            if n_b > n_f:
                movements.append("left")
            elif n_f > n_b:
                movements.append("right")
            else:
                movements.append("stay")

    if len(movements) == 0:
        return {
            "p_left": np.nan,
            "p_stay": np.nan,
            "p_right": np.nan,
            "n_left": 0,
            "n_stay": 0,
            "n_right": 0,
            "n_total": 0,
        }

    movements = pd.Series(movements)

    n_left = int(np.sum(movements == "left"))
    n_stay = int(np.sum(movements == "stay"))
    n_right = int(np.sum(movements == "right"))
    n_total = n_left + n_stay + n_right

    return {
        "p_left": n_left / n_total,
        "p_stay": n_stay / n_total,
        "p_right": n_right / n_total,
        "n_left": n_left,
        "n_stay": n_stay,
        "n_right": n_right,
        "n_total": n_total,
    }


# ============================================================
# RANDOM SIMULATION, CENSORED
# ============================================================

def simulate_random_trial_censored(
    start_pos,
    max_steps,
    max_travel,
    position_tolerance,
    movement_step_duration_s,
    rng,
    p_left,
    p_stay,
    p_right,
):
    pos = int(start_pos)

    for step in range(max_steps):
        direction = rng.choice(
            [-1, 0, 1],
            p=[p_left, p_stay, p_right]
        )

        pos = int(np.clip(pos + direction, -max_travel, max_travel))

        if abs(pos) <= position_tolerance:
            return {
                "sim_reached_home": True,
                "sim_steps_to_home": step + 1,
                "sim_time_to_home_censored_s": (step + 1) * movement_step_duration_s,
                "sim_final_pos": pos,
            }

    return {
        "sim_reached_home": False,
        "sim_steps_to_home": np.nan,
        "sim_time_to_home_censored_s": MAX_TRIAL_DURATION_S,
        "sim_final_pos": pos,
    }


def run_censored_simulations_by_start_position(
    actual_trials,
    max_travel,
    position_tolerance,
    max_random_steps,
    seed,
    p_left,
    p_stay,
    p_right,
):
    rng = np.random.default_rng(seed)
    rows = []

    observed_start_positions = sorted(actual_trials["start_pos"].unique())

    for start_pos in observed_start_positions:
        for sim_id in range(N_SIM_PER_START_POSITION):
            result = simulate_random_trial_censored(
                start_pos=start_pos,
                max_steps=max_random_steps,
                max_travel=max_travel,
                position_tolerance=position_tolerance,
                movement_step_duration_s=MOVEMENT_STEP_DURATION_S,
                rng=rng,
                p_left=p_left,
                p_stay=p_stay,
                p_right=p_right,
            )

            rows.append({
                "start_pos": int(start_pos),
                "sim_id": sim_id,
                **result,
            })

    return pd.DataFrame(rows)


# ============================================================
# CENSORED Z-SCORES
# ============================================================

def compute_censored_z_scores(actual_trials, sim_df):
    rows = []

    for _, trial in actual_trials.iterrows():
        start_pos = trial["start_pos"]

        sim_times = sim_df.loc[
            sim_df["start_pos"] == start_pos,
            "sim_time_to_home_censored_s"
        ].dropna()

        if len(sim_times) < 2:
            z = np.nan
            sim_mean = np.nan
            sim_std = np.nan
        else:
            sim_mean = sim_times.mean()
            sim_std = sim_times.std(ddof=1)

            if sim_std > 0:
                z = (trial["time_to_home_censored_s"] - sim_mean) / sim_std
            else:
                z = np.nan

        row = trial.to_dict()
        row["sim_mean_time_to_home_censored_s"] = sim_mean
        row["sim_std_time_to_home_censored_s"] = sim_std
        row["z_score_censored"] = z
        rows.append(row)

    return pd.DataFrame(rows)


def analyze_censored_z_scores(actual_with_z):
    z = actual_with_z["z_score_censored"].dropna()

    print("\n==============================")
    print("CENSORED Z-SCORE ANALYSIS")
    print("==============================")

    if len(z) == 0:
        print("No valid censored Z-scores available.")
        return

    print(f"Number of valid trials: {len(z)}")

    print("\n--- Faster than random ---")
    print(f"Z < 0      : {np.sum(z < 0):3d} ({100*np.mean(z < 0):5.1f}%)")
    print(f"Z < -1     : {np.sum(z < -1):3d} ({100*np.mean(z < -1):5.1f}%)")
    print(f"Z < -1.96  : {np.sum(z < -1.96):3d} ({100*np.mean(z < -1.96):5.1f}%)")

    print("\n--- Slower than random ---")
    print(f"Z > 0      : {np.sum(z > 0):3d} ({100*np.mean(z > 0):5.1f}%)")
    print(f"Z > 1      : {np.sum(z > 1):3d} ({100*np.mean(z > 1):5.1f}%)")
    print(f"Z > 1.96   : {np.sum(z > 1.96):3d} ({100*np.mean(z > 1.96):5.1f}%)")

    print("\n--- Summary statistics ---")
    print(f"Mean Z-score   : {np.mean(z): .3f}")
    print(f"Median Z-score : {np.median(z): .3f}")
    print(f"Std Z-score    : {np.std(z, ddof=1): .3f}")
    print(f"Minimum Z      : {np.min(z): .3f}")
    print(f"Maximum Z      : {np.max(z): .3f}")


# ============================================================
# PLOTTING
# ============================================================

def add_kde(ax, values, color, label, x_grid):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return

    try:
        kde = gaussian_kde(values)
        ax.plot(x_grid, kde(x_grid), color=color, linewidth=2.0, label=label)
    except Exception:
        return


def plot_censored_distributions(actual_with_z, sim_df, output_dir=None):
    start_positions = sorted(actual_with_z["start_pos"].unique())

    n_cols = 3
    n_rows = int(np.ceil(len(start_positions) / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.8 * n_cols, 4.2 * n_rows),
        sharex=True,
        sharey=False
    )

    axes = np.array(axes).reshape(-1)

    for ax, start_pos in zip(axes, start_positions):
        actual_pos = actual_with_z[actual_with_z["start_pos"] == start_pos]
        sim_pos = sim_df[sim_df["start_pos"] == start_pos]

        actual_times = actual_pos["time_to_home_censored_s"].dropna()
        sim_times = sim_pos["sim_time_to_home_censored_s"].dropna()

        x_grid = np.linspace(0, MAX_TRIAL_DURATION_S, 400)
        bins = np.linspace(0, MAX_TRIAL_DURATION_S, 24)

        if len(sim_times) > 0:
            ax.hist(
                sim_times,
                bins=bins,
                density=True,
                alpha=0.30,
                color="tab:blue",
                label="Simulated censored"
            )

            add_kde(
                ax=ax,
                values=sim_times,
                color="tab:blue",
                label="Simulated KDE",
                x_grid=x_grid
            )

        if len(actual_times) > 0:
            ax.hist(
                actual_times,
                bins=bins,
                density=True,
                alpha=0.25,
                color="lightcoral",
                label="Experimental censored"
            )

            add_kde(
                ax=ax,
                values=actual_times,
                color="lightcoral",
                label="Experimental KDE",
                x_grid=x_grid
            )

            for _, row in actual_pos.iterrows():
                t = row["time_to_home_censored_s"]
                trial = int(row["trial"])

                ax.axvline(
                    t,
                    color="darkred",
                    linewidth=1.3,
                    alpha=0.95
                )

                ax.annotate(
                    str(trial),
                    xy=(t, 0.95),
                    xycoords=("data", "axes fraction"),
                    xytext=(2, -2),
                    textcoords="offset points",
                    rotation=90,
                    color="darkred",
                    fontsize=8,
                    ha="left",
                    va="top"
                )

        ax.set_xlim(0, MAX_TRIAL_DURATION_S)
        ax.set_title(f"Starting position {start_pos}")
        ax.set_xlabel("Censored time to home target (s)")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    for ax in axes[len(start_positions):]:
        ax.axis("off")

    fig.suptitle(
        "Censored time-to-home distributions per starting position",
        fontsize=16
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if output_dir is not None:
        plt.savefig(
            output_dir / "censored_time_to_home_distributions.png",
            dpi=300,
            bbox_inches="tight"
        )


def plot_censored_z_scores_over_trials(actual_with_z, output_dir=None):
    z_df = actual_with_z.sort_values("trial").copy()
    z_df = z_df.dropna(subset=["z_score_censored"])

    if len(z_df) < 2:
        print("[WARNING] Not enough valid Z-scores for regression.")
        return

    x = z_df["trial"].values.astype(float)
    y = z_df["z_score_censored"].values.astype(float)

    # Linear regression
    from scipy.stats import linregress
    reg = linregress(x, y)

    x_fit = np.linspace(x.min(), x.max(), 300)
    y_fit = reg.intercept + reg.slope * x_fit

    plt.figure(figsize=(10, 5))

    # Trial Z-scores
    plt.plot(
        x,
        y,
        marker="o",
        linewidth=1.5,
        color="darkred",
        alpha=0.85,
        label="Censored Z-score per trial"
    )

    # Regression line
    plt.plot(
        x_fit,
        y_fit,
        color="black",
        linewidth=2.2,
        label=(
            f"Regression: slope={reg.slope:.3f}, "
            f"p={reg.pvalue:.3f}, "
            f"R²={reg.rvalue**2:.3f}"
        )
    )

    plt.axhline(
        0,
        color="black",
        linestyle="-",
        linewidth=1.0,
        alpha=0.7
    )

    plt.axhline(
        1.96,
        color="grey",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8,
        label="±1.96"
    )

    plt.axhline(
        -1.96,
        color="grey",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8
    )

    plt.xlabel("Trial number")
    plt.ylabel("Censored Z-score")
    plt.ylim(-5, 5)
    plt.title("Naive mouse trial-wise Z-score compared with simulated random baseline")

    plt.grid(True, alpha=0.3)
    plt.legend()

    print("\n==============================")
    print("Z-SCORE REGRESSION")
    print("==============================")
    print(f"Number of trials: {len(z_df)}")
    print(f"Slope: {reg.slope:.4f} Z-score units per trial")
    print(f"Intercept: {reg.intercept:.4f}")
    print(f"R-value: {reg.rvalue:.4f}")
    print(f"R²: {reg.rvalue**2:.4f}")
    print(f"p-value: {reg.pvalue:.4g}")
    print(f"Standard error of slope: {reg.stderr:.4f}")

    if reg.slope < 0:
        print("Interpretation: Z-scores decrease over trials, suggesting improvement relative to random baseline.")
    elif reg.slope > 0:
        print("Interpretation: Z-scores increase over trials, suggesting worsening relative to random baseline.")
    else:
        print("Interpretation: No trend in Z-scores over trials.")

    if output_dir is not None:
        plt.savefig(
            output_dir / "censored_z_scores_over_trials.png",
            dpi=300,
            bbox_inches="tight"
        )

def plot_z_score_distribution(actual_with_z, output_dir=None):
    z = actual_with_z["z_score_censored"].dropna()

    if len(z) == 0:
        print("[WARNING] No valid Z-scores to plot.")
        return

    plt.figure(figsize=(8, 5))

    bins = np.linspace(
        np.floor(z.min()) - 0.5,
        np.ceil(z.max()) + 0.5,
        25
    )

    plt.hist(
        z,
        bins=bins,
        density=True,
        alpha=0.35,
        color="darkred",
        label="Experimental Z-score distribution"
    )

    # KDE
    if len(z) > 2 and np.std(z) > 1e-6:
        try:
            kde = gaussian_kde(z)

            x_grid = np.linspace(
                bins.min(),
                bins.max(),
                400
            )

            plt.plot(
                x_grid,
                kde(x_grid),
                color="darkred",
                linewidth=2.0,
                label="Experimental Z-score KDE"
            )

        except Exception:
            pass

    # Reference lines
    plt.axvline(
        0,
        color="black",
        linestyle="-",
        linewidth=1.2,
        alpha=0.8,
        label="Random expectation"
    )

    plt.axvline(
        -1.96,
        color="grey",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8,
        label="±1.96"
    )

    plt.axvline(
        1.96,
        color="grey",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8
    )

    plt.xlabel("Censored Z-score")
    plt.ylabel("Density")
    plt.xlim(-6, 6)
    plt.title("Distribution of censored Z-scores across trials")

    plt.grid(True, alpha=0.3)
    plt.legend()

    if output_dir is not None:
        plt.savefig(
            output_dir / "z_score_distribution.png",
            dpi=300,
            bbox_inches="tight"
        )

# ============================================================
# MAIN
# ============================================================

def main():
    if SAVE_OUTPUTS:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df, actual_trials, max_travel, position_tolerance = load_and_extract_multiple_files(
        FILE_PATHS
    )

    if actual_trials.empty:
        raise RuntimeError("No finished ACTIVE trials found.")

    empirical_probs = estimate_empirical_move_probabilities_from_experiment(
        df=df,
        movement_step_duration_s=MOVEMENT_STEP_DURATION_S,
    )

    if SIM_PROB_MODE == "empirical" and empirical_probs["n_total"] > 0:
        p_left = empirical_probs["p_left"]
        p_stay = empirical_probs["p_stay"]
        p_right = empirical_probs["p_right"]
    else:
        p_left = P_LEFT
        p_stay = P_STAY
        p_right = P_RIGHT

    if not np.isclose(p_left + p_stay + p_right, 1.0):
        raise ValueError("Simulation probabilities do not sum to 1.")

    max_random_steps = int(np.floor(MAX_TRIAL_DURATION_S / MOVEMENT_STEP_DURATION_S))

    print("\n==============================")
    print("SETTINGS")
    print("==============================")
    print("Loaded files:")
    for fp in FILE_PATHS:
        print(f"  - {fp}")
    print(f"MAX_TRAVEL: ±{max_travel}")
    print(f"POSITION_TOLERANCE: {position_tolerance}")
    print(f"MAX_TRIAL_DURATION_S: {MAX_TRIAL_DURATION_S}")
    print(f"MOVEMENT_STEP_DURATION_S: {MOVEMENT_STEP_DURATION_S}")
    print(f"Maximum random movement opportunities: {max_random_steps}")
    print(f"Simulations per starting position: {N_SIM_PER_START_POSITION}")

    print("\n==============================")
    print("SIMULATION PROBABILITIES USED")
    print("==============================")
    print(f"Mode: {SIM_PROB_MODE}")
    print(f"P(left)  = {p_left:.3f}")
    print(f"P(stay)  = {p_stay:.3f}")
    print(f"P(right) = {p_right:.3f}")

    sim_df = run_censored_simulations_by_start_position(
        actual_trials=actual_trials,
        max_travel=max_travel,
        position_tolerance=position_tolerance,
        max_random_steps=max_random_steps,
        seed=RANDOM_SEED,
        p_left=p_left,
        p_stay=p_stay,
        p_right=p_right,
    )

    actual_with_z = compute_censored_z_scores(
        actual_trials=actual_trials,
        sim_df=sim_df,
    )

    print("\n==============================")
    print("SUMMARY")
    print("==============================")
    print(f"Number of actual trials: {len(actual_trials)}")
    print(f"Actual reached-home rate: {actual_trials['reached_home'].mean():.3f}")
    print(f"Simulated reached-home rate: {sim_df['sim_reached_home'].mean():.3f}")
    print(f"Actual mean censored time: {actual_trials['time_to_home_censored_s'].mean():.3f} s")
    print(f"Simulated mean censored time: {sim_df['sim_time_to_home_censored_s'].mean():.3f} s")

    analyze_censored_z_scores(actual_with_z)

    print("\n==============================")
    print("EMPIRICAL MOVEMENT PROBABILITIES FROM EXPERIMENT")
    print("==============================")
    print(f"Estimated from {empirical_probs['n_total']} movement opportunities of {MOVEMENT_STEP_DURATION_S} s each:")
    print(f"Left bins  : {empirical_probs['n_left']}")
    print(f"Stay bins  : {empirical_probs['n_stay']}")
    print(f"Right bins : {empirical_probs['n_right']}")
    print(f"P(left)    = {empirical_probs['p_left']:.3f}")
    print(f"P(stay)    = {empirical_probs['p_stay']:.3f}")
    print(f"P(right)   = {empirical_probs['p_right']:.3f}")

    if SAVE_OUTPUTS:
        actual_trials.to_csv(
            OUTPUT_DIR / "actual_trials_censored.csv",
            index=False
        )
        sim_df.to_csv(
            OUTPUT_DIR / "simulated_trials_censored.csv",
            index=False
        )
        actual_with_z.to_csv(
            OUTPUT_DIR / "actual_trials_censored_z_scores.csv",
            index=False
        )

        print(f"\nSaved outputs to:")
        print(OUTPUT_DIR)

    plot_censored_distributions(
        actual_with_z=actual_with_z,
        sim_df=sim_df,
        output_dir=OUTPUT_DIR if SAVE_OUTPUTS else None,
    )

    plot_censored_z_scores_over_trials(
        actual_with_z=actual_with_z,
        output_dir=OUTPUT_DIR if SAVE_OUTPUTS else None,
    )

    plot_z_score_distribution(
        actual_with_z=actual_with_z,
        output_dir=OUTPUT_DIR if SAVE_OUTPUTS else None,
    )

    # print(actual_trials[[
    #     "trial",
    #     "start_pos",
    #     "reached_home",
    #     "time_to_home_censored_s",
    #     "final_pos"
    # ]])
    plt.show()

    return actual_trials, sim_df, actual_with_z


if __name__ == "__main__":
    actual_trials, sim_df, actual_with_z = main()