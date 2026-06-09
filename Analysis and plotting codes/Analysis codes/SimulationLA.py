import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os


# ============================================================
# USER SETTINGS
# ============================================================
DATA_DIR = Path(os.getenv("LA_RESULTS_PATH", "./data/la_results"))

FILE_PATH = DATA_DIR / os.getenv("RANDOM_BASELINE_H5_FILE", "example_recording.h5")

N_SIM_PER_START_POSITION = 1000
RANDOM_SEED = 42

# If None, the maximum observed active trial length is used.
# You can also set this manually, for example: MAX_RANDOM_STEPS = 220
MAX_RANDOM_STEPS = None

SAVE_OUTPUTS = True
OUTPUT_DIR = Path(
    os.getenv(
        "RANDOM_BASELINE_OUTPUT_DIR",
        DATA_DIR / "random_baseline_analysis"
    )
)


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

        trial_counter = np.array(viz["trial_counter"])
        trial_state = read_str_array(viz["trial_state"])
        motor_pos = np.array(viz["motor_pos"])
        target_pos = np.array(viz["target_pos"])

        max_travel = int(h5["meta"].attrs.get("max_travel", 10)) if "max_travel" in h5["meta"].attrs else 10
        position_tolerance = float(h5["meta"].attrs.get("position_tolerance", 0.0))

        if "trial" in h5:
            trial_end_counter = np.array(h5["trial"]["end_counter"])
            trial_end_reason = read_str_array(h5["trial"]["end_reason"])
        else:
            trial_end_counter = np.array([])
            trial_end_reason = np.array([])

    df = pd.DataFrame({
        "trial": trial_counter,
        "state": trial_state,
        "motor_pos": motor_pos,
        "target_pos": target_pos,
    })

    end_df = pd.DataFrame({
        "trial": trial_end_counter,
        "reason": trial_end_reason,
    })

    return df, end_df, max_travel, position_tolerance


def extract_actual_trials(df, end_df, position_tolerance):
    rows = []
    active_df = df[df["state"] == "ACTIVE"].copy()

    for trial, g in active_df.groupby("trial"):
        if trial == 0:
            continue

        g = g.reset_index(drop=True)

        start_pos = int(g["motor_pos"].iloc[0])
        n_steps = len(g)

        reached_center = np.any(np.abs(g["motor_pos"].values) <= position_tolerance)

        if len(end_df) > 0 and trial in set(end_df["trial"]):
            reason = end_df.loc[end_df["trial"] == trial, "reason"].iloc[-1]
            success = reason.startswith("SUCCESS")
        else:
            reason = "UNKNOWN"
            success = bool(reached_center)

        final_pos = int(g["motor_pos"].iloc[-1])

        rows.append({
            "trial": int(trial),
            "start_pos": start_pos,
            "n_active_samples": n_steps,
            "actual_success": bool(success),
            "actual_final_pos": final_pos,
            "actual_abs_final_pos": abs(final_pos),
            "end_reason": reason,
        })

    return pd.DataFrame(rows)


# ============================================================
# RANDOM MOVEMENT PROBABILITIES
# ============================================================

P_LEFT = 0.25
P_STAY = 0.50
P_RIGHT = 0.25

assert np.isclose(P_LEFT + P_STAY + P_RIGHT, 1.0), \
    "Movement probabilities must sum to 1."


def simulate_random_trial(start_pos, n_steps, max_travel, position_tolerance, rng):

    pos = int(start_pos)

    for step in range(n_steps):

        direction = rng.choice(
            [-1, 0, 1],
            p=[P_LEFT, P_STAY, P_RIGHT]
        )

        pos = int(np.clip(pos + direction, -max_travel, max_travel))

        if abs(pos) <= position_tolerance:
            return {
                "success": True,
                "steps_to_success": step + 1,
                "final_pos": pos,
                "abs_final_pos": abs(pos),
            }

    return {
        "success": False,
        "steps_to_success": np.nan,
        "final_pos": pos,
        "abs_final_pos": abs(pos),
    }

def run_random_baseline_by_start_position(
    actual_trials,
    max_travel,
    position_tolerance,
    n_sim_per_start_position,
    max_random_steps,
    seed,
):
    rng = np.random.default_rng(seed)
    sim_rows = []

    observed_start_positions = sorted(actual_trials["start_pos"].unique())

    for start_pos in observed_start_positions:
        for sim_id in range(n_sim_per_start_position):
            result = simulate_random_trial(
                start_pos=start_pos,
                n_steps=max_random_steps,
                max_travel=max_travel,
                position_tolerance=position_tolerance,
                rng=rng,
            )

            sim_rows.append({
                "start_pos": int(start_pos),
                "sim_id": sim_id,
                "n_steps_allowed": max_random_steps,
                "sim_success": result["success"],
                "sim_steps_to_success": result["steps_to_success"],
                "sim_final_pos": result["final_pos"],
                "sim_abs_final_pos": result["abs_final_pos"],
            })

    return pd.DataFrame(sim_rows)


def summarize_by_start_position(actual_trials, sim_df):
    actual_summary = (
        actual_trials
        .groupby("start_pos")
        .agg(
            n_actual_trials=("trial", "count"),
            actual_success_rate=("actual_success", "mean"),
            actual_abs_final_mean=("actual_abs_final_pos", "mean"),
            actual_abs_final_median=("actual_abs_final_pos", "median"),
        )
        .reset_index()
    )

    sim_summary = (
        sim_df
        .groupby("start_pos")
        .agg(
            random_success_rate=("sim_success", "mean"),
            random_abs_final_mean=("sim_abs_final_pos", "mean"),
            random_abs_final_median=("sim_abs_final_pos", "median"),
            random_abs_final_p05=("sim_abs_final_pos", lambda x: np.percentile(x, 5)),
            random_abs_final_p95=("sim_abs_final_pos", lambda x: np.percentile(x, 95)),
        )
        .reset_index()
    )

    return actual_summary.merge(sim_summary, on="start_pos", how="left")


def add_random_expectation_to_trials(actual_trials, start_summary):
    cols = [
        "start_pos",
        "random_success_rate",
        "random_abs_final_mean",
        "random_abs_final_median",
        "random_abs_final_p05",
        "random_abs_final_p95",
    ]

    return actual_trials.merge(start_summary[cols], on="start_pos", how="left")


def make_plots(start_summary, sim_df, output_dir=None):
    # Plot 1: success rate by starting position
    plt.figure(figsize=(8, 5))
    plt.plot(
        start_summary["start_pos"],
        start_summary["random_success_rate"],
        marker="o",
        label="Random baseline"
    )
    plt.scatter(
        start_summary["start_pos"],
        start_summary["actual_success_rate"],
        label="Actual"
    )
    plt.xlabel("Starting position")
    plt.ylabel("Success rate")
    plt.title("Actual success rate compared with random baseline")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()

    if output_dir is not None:
        plt.savefig(output_dir / "success_rate_by_start_position.png", dpi=300, bbox_inches="tight")

    plt.show()

    # Plot 2: final distance by starting position
    plt.figure(figsize=(8, 5))
    plt.plot(
        start_summary["start_pos"],
        start_summary["random_abs_final_mean"],
        marker="o",
        label="Random baseline mean"
    )
    plt.scatter(
        start_summary["start_pos"],
        start_summary["actual_abs_final_mean"],
        label="Actual mean"
    )
    plt.xlabel("Starting position")
    plt.ylabel("Final absolute distance from centre")
    plt.title("Final distance compared with random baseline")
    plt.grid(True, alpha=0.3)
    plt.legend()

    if output_dir is not None:
        plt.savefig(output_dir / "final_distance_by_start_position.png", dpi=300, bbox_inches="tight")

    plt.show()

    # Plot 3: full random distribution of final absolute position
    plt.figure(figsize=(8, 5))
    plt.hist(
        sim_df["sim_abs_final_pos"],
        bins=np.arange(-0.5, sim_df["sim_abs_final_pos"].max() + 1.5, 1),
        alpha=0.7
    )
    plt.xlabel("Final absolute distance from centre")
    plt.ylabel("Number of simulated trials")
    plt.title("Random baseline final distance distribution")
    plt.grid(True, alpha=0.3)

    if output_dir is not None:
        plt.savefig(output_dir / "random_final_distance_distribution.png", dpi=300, bbox_inches="tight")

    plt.show()


# ============================================================
# MAIN
# ============================================================

def main():
    if SAVE_OUTPUTS:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df, end_df, max_travel, position_tolerance = load_h5_results(FILE_PATH)

    print(f"Loaded file: {FILE_PATH}")
    print(f"MAX_TRAVEL: ±{max_travel}")
    print(f"POSITION_TOLERANCE: {position_tolerance}")

    actual_trials = extract_actual_trials(df, end_df, position_tolerance)

    if actual_trials.empty:
        raise RuntimeError("No ACTIVE trials found in the HDF5 file.")

    if MAX_RANDOM_STEPS is None:
        max_random_steps = int(actual_trials["n_active_samples"].max())
    else:
        max_random_steps = int(MAX_RANDOM_STEPS)

    print(f"Number of actual trials found: {len(actual_trials)}")
    print(f"Observed starting positions: {sorted(actual_trials['start_pos'].unique())}")
    print(f"Random simulations per starting position: {N_SIM_PER_START_POSITION}")
    print(f"Steps allowed per random simulation: {max_random_steps}")
    print("Random movement probabilities: left = 0.25, stay = 0.50, right = 0.25")

    sim_df = run_random_baseline_by_start_position(
        actual_trials=actual_trials,
        max_travel=max_travel,
        position_tolerance=position_tolerance,
        n_sim_per_start_position=N_SIM_PER_START_POSITION,
        max_random_steps=max_random_steps,
        seed=RANDOM_SEED,
    )

    start_summary = summarize_by_start_position(actual_trials, sim_df)
    trial_summary = add_random_expectation_to_trials(actual_trials, start_summary)

    actual_success_rate = actual_trials["actual_success"].mean()
    random_success_rate = sim_df["sim_success"].mean()

    print("\n==============================")
    print("SUMMARY")
    print("==============================")
    print(f"Actual success rate:  {actual_success_rate:.3f}")
    print(f"Random success rate:  {random_success_rate:.3f}")
    print(f"Number of simulations: {len(sim_df)}")

    print("\nPer-start-position summary:")
    print(start_summary)

    if SAVE_OUTPUTS:
        actual_trials.to_csv(OUTPUT_DIR / "actual_trials.csv", index=False)
        sim_df.to_csv(OUTPUT_DIR / "random_simulations_by_start_position.csv", index=False)
        start_summary.to_csv(OUTPUT_DIR / "summary_by_start_position.csv", index=False)
        trial_summary.to_csv(OUTPUT_DIR / "trial_summary_actual_vs_random.csv", index=False)

        print(f"\nSaved outputs to:")
        print(OUTPUT_DIR)

    make_plots(
        start_summary=start_summary,
        sim_df=sim_df,
        output_dir=OUTPUT_DIR if SAVE_OUTPUTS else None,
    )

    return actual_trials, sim_df, start_summary, trial_summary


if __name__ == "__main__":
    actual_trials, sim_df, start_summary, trial_summary = main()