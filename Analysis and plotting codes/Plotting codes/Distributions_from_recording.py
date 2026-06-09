import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import gaussian_kde
import os


# ============================================================
# USER SETTINGS
# ============================================================

DATA_DIR = Path(os.getenv("LA_RESULTS_PATH", "./data/la_results"))

FILE_PATH = DATA_DIR / os.getenv(
    "RANDOM_TIME_TO_HOME_H5_FILE",
    "example_recording.h5"
)

N_SIM_PER_START_POSITION = 1000
RANDOM_SEED = 42

MAX_TRIAL_DURATION_S = 45.0
MOVEMENT_STEP_DURATION_S = 1.0

SIM_PROB_MODE = "manual"  # "manual" or "empirical"

P_LEFT = 0.25
P_STAY = 0.5
P_RIGHT = 0.25

SAVE_OUTPUTS = True
OUTPUT_DIR = Path(
    os.getenv(
        "RANDOM_TIME_TO_HOME_OUTPUT_DIR",
        DATA_DIR / "random_time_to_home_analysis"
    )
)

assert np.isclose(P_LEFT + P_STAY + P_RIGHT, 1.0), "Probabilities must sum to 1."


# ============================================================
# HELPERS
# ============================================================

def read_str_array(x):
    return np.array([
        s.decode("utf-8") if isinstance(s, bytes) else str(s)
        for s in x
    ])


def load_h5_results(file_path):
    with h5py.File(file_path, "r") as h5:
        viz = h5["viz"]

        df = pd.DataFrame({
            "timestamp": read_str_array(viz["timestamps"]),
            "trial": np.array(viz["trial_counter"]),
            "state": read_str_array(viz["trial_state"]),
            "motor_pos": np.array(viz["motor_pos"]),
            "target_pos": np.array(viz["target_pos"]),
        })

        max_travel = int(h5["meta"].attrs.get("max_travel", 10)) if "max_travel" in h5["meta"].attrs else 10
        position_tolerance = float(h5["meta"].attrs.get("position_tolerance", 0.0))

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df, max_travel, position_tolerance


def extract_actual_trials(df, position_tolerance):
    rows = []
    active_df = df[df["state"] == "ACTIVE"].copy()

    for trial, g in active_df.groupby("trial"):
        if trial == 0:
            continue

        g = g.sort_values("timestamp").reset_index(drop=True)

        start_pos = int(g["motor_pos"].iloc[0])
        n_active_samples = len(g)

        home_mask = np.abs(g["motor_pos"].values) <= position_tolerance
        reached_home = bool(np.any(home_mask))

        if reached_home:
            first_home_idx = int(np.where(home_mask)[0][0])

            if pd.notna(g["timestamp"].iloc[0]) and pd.notna(g["timestamp"].iloc[first_home_idx]):
                time_to_home_s = (
                    g["timestamp"].iloc[first_home_idx] - g["timestamp"].iloc[0]
                ).total_seconds()
            else:
                time_to_home_s = np.nan
        else:
            first_home_idx = np.nan
            time_to_home_s = np.nan

        if pd.notna(time_to_home_s) and time_to_home_s > MAX_TRIAL_DURATION_S:
            time_to_home_s = MAX_TRIAL_DURATION_S

        rows.append({
            "trial": int(trial),
            "start_pos": start_pos,
            "n_active_samples": n_active_samples,
            "reached_home": reached_home,
            "steps_to_home": first_home_idx,
            "time_to_home_s": time_to_home_s,
            "final_pos": int(g["motor_pos"].iloc[-1]),
            "abs_final_pos": abs(int(g["motor_pos"].iloc[-1])),
        })

    return pd.DataFrame(rows)


def estimate_empirical_move_probabilities_from_experiment(file_path, movement_step_duration_s=1.0):
    """
    Estimate empirical movement probabilities from experimental ACTIVE-state commands,
    binned into movement windows of approximately 1 second.

    Per 1-second bin:
    - if at least one B command occurs and no F command, bin = left
    - if at least one F command occurs and no B command, bin = right
    - if both occur, use the net command count
    - if no F/B command occurs, bin = stay
    """

    with h5py.File(file_path, "r") as h5:
        viz = h5["viz"]

        timestamps = read_str_array(viz["timestamps"])
        state = read_str_array(viz["trial_state"])
        trial = np.array(viz["trial_counter"])
        cmd = read_str_array(viz["cmd"])

    df_cmd = pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps, errors="coerce"),
        "state": state,
        "trial": trial,
        "cmd": cmd,
    })

    df_cmd = df_cmd[df_cmd["state"] == "ACTIVE"].copy()
    df_cmd = df_cmd.dropna(subset=["timestamp"])

    movements = []

    for trial_id, g in df_cmd.groupby("trial"):
        if trial_id == 0:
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

def simulate_random_trial(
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
                "sim_time_to_home_s": (step + 1) * movement_step_duration_s,
                "sim_final_pos": pos,
            }

    return {
        "sim_reached_home": False,
        "sim_steps_to_home": np.nan,
        "sim_time_to_home_s": np.nan,
        "sim_final_pos": pos,
    }


def run_simulations_by_start_position(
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
            result = simulate_random_trial(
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


def compute_z_scores(actual_trials, sim_df):
    rows = []

    for _, trial in actual_trials.iterrows():
        start_pos = trial["start_pos"]

        sim_times = sim_df.loc[
            (sim_df["start_pos"] == start_pos) &
            (sim_df["sim_reached_home"]),
            "sim_time_to_home_s"
        ].dropna()

        if len(sim_times) < 2 or not trial["reached_home"]:
            z = np.nan
            sim_mean = np.nan
            sim_std = np.nan
        else:
            sim_mean = sim_times.mean()
            sim_std = sim_times.std(ddof=1)
            z = (trial["time_to_home_s"] - sim_mean) / sim_std if sim_std > 0 else np.nan

        rows.append({
            **trial.to_dict(),
            "sim_mean_time_to_home_s": sim_mean,
            "sim_std_time_to_home_s": sim_std,
            "z_score": z,
        })

    return pd.DataFrame(rows)


def analyze_z_scores(actual_with_z):
    z = actual_with_z["z_score"].dropna()

    print("\n==============================")
    print("Z-SCORE ANALYSIS")
    print("==============================")

    if len(z) == 0:
        print("No valid Z-scores available.")
        return

    n = len(z)

    print(f"Number of valid trials: {n}")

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


def plot_all_start_positions(actual_with_z, sim_df, output_dir=None):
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
        actual_pos = actual_with_z[
            (actual_with_z["start_pos"] == start_pos) &
            (actual_with_z["reached_home"])
        ]

        sim_pos = sim_df[
            (sim_df["start_pos"] == start_pos) &
            (sim_df["sim_reached_home"])
        ]

        actual_times = actual_pos["time_to_home_s"].dropna()
        sim_times = sim_pos["sim_time_to_home_s"].dropna()

        x_grid = np.linspace(0, MAX_TRIAL_DURATION_S, 400)
        bins = np.linspace(0, MAX_TRIAL_DURATION_S, 24)

        if len(sim_times) > 0:
            ax.hist(
                sim_times,
                bins=bins,
                density=True,
                alpha=0.30,
                color="tab:blue",
                label="Simulated histogram"
            )

            add_kde(
                ax=ax,
                values=sim_times,
                color="tab:blue",
                label="Simulated KDE",
                x_grid=x_grid
            )
        else:
            ax.text(
                0.5, 0.5,
                "No simulated trials\nreached home",
                ha="center",
                va="center",
                transform=ax.transAxes
            )

        if len(actual_times) > 0:
            ax.hist(
                actual_times,
                bins=bins,
                density=True,
                alpha=0.25,
                color="lightcoral",
                label="Experimental histogram"
            )

            add_kde(
                ax=ax,
                values=actual_times,
                color="lightcoral",
                label="Experimental KDE",
                x_grid=x_grid
            )

            for _, row in actual_pos.iterrows():
                t = row["time_to_home_s"]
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

        ax.axvline(MAX_TRIAL_DURATION_S, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xlim(0, MAX_TRIAL_DURATION_S)
        ax.set_title(f"Starting position {start_pos}")
        ax.set_xlabel("Time to home target (s)")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    for ax in axes[len(start_positions):]:
        ax.axis("off")

    fig.suptitle("Time-to-home distributions per starting position", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if output_dir is not None:
        plt.savefig(
            output_dir / "all_start_positions_time_to_home_kde.png",
            dpi=300,
            bbox_inches="tight"
        )


def plot_z_scores_over_trials(actual_with_z, output_dir=None):
    z_df = actual_with_z.sort_values("trial").copy()

    plt.figure(figsize=(10, 5))

    plt.plot(
        z_df["trial"],
        z_df["z_score"],
        marker="o",
        linewidth=1.5,
        color="darkred",
        label="Z-score per trial"
    )

    plt.axhline(0, color="black", linestyle="-", linewidth=1.0, alpha=0.7)
    plt.axhline(1.96, color="grey", linestyle="--", linewidth=1.0, alpha=0.8, label="±1.96")
    plt.axhline(-1.96, color="grey", linestyle="--", linewidth=1.0, alpha=0.8)

    plt.xlabel("Trial number")
    plt.ylabel("Z-score")
    plt.title("Trial-wise Z-score compared with random baseline")
    plt.grid(True, alpha=0.3)
    plt.legend()

    if output_dir is not None:
        plt.savefig(
            output_dir / "z_scores_over_trials.png",
            dpi=300,
            bbox_inches="tight"
        )


# ============================================================
# MAIN
# ============================================================

def main():
    if SAVE_OUTPUTS:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df, max_travel, position_tolerance = load_h5_results(FILE_PATH)

    actual_trials = extract_actual_trials(
        df=df,
        position_tolerance=position_tolerance,
    )

    if actual_trials.empty:
        raise RuntimeError("No ACTIVE trials found.")

    empirical_probs = estimate_empirical_move_probabilities_from_experiment(
        file_path=FILE_PATH,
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

    max_random_steps = int(np.floor(MAX_TRIAL_DURATION_S / MOVEMENT_STEP_DURATION_S))

    print(f"Loaded file: {FILE_PATH}")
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
    print(f"P(left) = {p_left:.3f}")
    print(f"P(stay) = {p_stay:.3f}")
    print(f"P(right) = {p_right:.3f}")

    sim_df = run_simulations_by_start_position(
        actual_trials=actual_trials,
        max_travel=max_travel,
        position_tolerance=position_tolerance,
        max_random_steps=max_random_steps,
        seed=RANDOM_SEED,
        p_left=p_left,
        p_stay=p_stay,
        p_right=p_right,
    )

    actual_with_z = compute_z_scores(actual_trials, sim_df)

    print("\n==============================")
    print("SUMMARY")
    print("==============================")
    print(f"Actual reached-home rate: {actual_trials['reached_home'].mean():.3f}")
    print(f"Simulated reached-home rate: {sim_df['sim_reached_home'].mean():.3f}")

    analyze_z_scores(actual_with_z)

    print("\n==============================")
    print("EMPIRICAL MOVEMENT PROBABILITIES FROM EXPERIMENT")
    print("==============================")
    print(f"Left moves  : {empirical_probs['n_left']}")
    print(f"Stay events : {empirical_probs['n_stay']}")
    print(f"Right moves : {empirical_probs['n_right']}")
    print(f"Total       : {empirical_probs['n_total']}")
    print(f"P(left)     = {empirical_probs['p_left']:.3f}")
    print(f"P(stay)     = {empirical_probs['p_stay']:.3f}")
    print(f"P(right)    = {empirical_probs['p_right']:.3f}")

    if SAVE_OUTPUTS:
        actual_trials.to_csv(OUTPUT_DIR / "actual_trials_time_to_home.csv", index=False)
        sim_df.to_csv(OUTPUT_DIR / "simulated_time_to_home_by_start_position.csv", index=False)
        actual_with_z.to_csv(OUTPUT_DIR / "actual_trials_with_z_scores.csv", index=False)

        print(f"\nSaved outputs to:")
        print(OUTPUT_DIR)

    plot_all_start_positions(
        actual_with_z=actual_with_z,
        sim_df=sim_df,
        output_dir=OUTPUT_DIR if SAVE_OUTPUTS else None,
    )

    plot_z_scores_over_trials(
        actual_with_z=actual_with_z,
        output_dir=OUTPUT_DIR if SAVE_OUTPUTS else None,
    )

    plt.show()

    return actual_trials, sim_df, actual_with_z


if __name__ == "__main__":
    actual_trials, sim_df, actual_with_z = main()