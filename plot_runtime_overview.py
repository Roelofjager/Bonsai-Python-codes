import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Patch


# ============================================================
# USER SETTINGS
# ============================================================

BASE_DIR = Path(
    r"\\freenasc\WhiskerStore\Users\Roelof\Bonsai Code and Workflows\LA results\runtime_tables"
)

DATASET_NAME = "recording_data_260512_N1_BMI_Block1V2"

RUNTIME_CSV = BASE_DIR / f"{DATASET_NAME}_runtime_table.csv"
MOTOR_CSV = BASE_DIR / f"{DATASET_NAME}_motor_table.csv"

OUTPUT_DIR = BASE_DIR / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)

SAVE_FIGURE = True

USE_RELATIVE_WINDOW = True
START_S = 0.0
END_S = 180.0

USE_TRIAL_WINDOW = False
TRIAL_ID = 5
PAD_S = 5.0


# ============================================================
# COLORS
# ============================================================

COLOR_STATE_LINE = "black"

COLOR_REST_BAND = "0.90"
COLOR_POSITIONING_BAND = "#fff2a8"
COLOR_ACTIVE_BAND = "#cdecc9"
COLOR_CALIBRATING_BAND = "#cfe8f3"

COLOR_MOTOR = "tab:blue"
COLOR_TARGET = "tab:orange"

COLOR_FORWARD = "tab:green"
COLOR_BACKWARD = "tab:red"

COLOR_DECODER = "tab:purple"

COLOR_CMD_F = "tab:green"
COLOR_CMD_B = "tab:red"
COLOR_CMD_G = "tab:orange"

COLOR_REWARD = "tab:blue"


# ============================================================
# HELPERS
# ============================================================

def load_tables():
    runtime = pd.read_csv(RUNTIME_CSV)
    motor = pd.read_csv(MOTOR_CSV)

    runtime["t"] = pd.to_datetime(runtime["t"], errors="coerce")
    motor["t"] = pd.to_datetime(motor["t"], errors="coerce")

    runtime = runtime.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    motor = motor.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    runtime["time_s"] = (
        runtime["t"] - runtime["t"].iloc[0]
    ).dt.total_seconds()

    motor["time_s"] = (
        motor["t"] - runtime["t"].iloc[0]
    ).dt.total_seconds()

    return runtime, motor


def state_to_numeric(states):
    mapping = {
        "REST": 0,
        "POSITIONING": 1,
        "ACTIVE": 2,
        "CALIBRATING": 3,
    }
    return states.map(mapping).fillna(-1)


def choose_window(runtime):
    if USE_TRIAL_WINDOW:
        trial = runtime[runtime["trial_counter"] == TRIAL_ID]

        if trial.empty:
            raise ValueError(f"Trial {TRIAL_ID} not found.")

        start_s = trial["time_s"].min() - PAD_S
        end_s = trial["time_s"].max() + PAD_S

        return max(0, start_s), end_s

    if USE_RELATIVE_WINDOW:
        return START_S, END_S

    raise ValueError("Select a valid window mode.")


def slice_window(runtime, motor, start_s, end_s):
    rt = runtime[
        (runtime["time_s"] >= start_s) &
        (runtime["time_s"] <= end_s)
    ].copy()

    mt = motor[
        (motor["time_s"] >= start_s) &
        (motor["time_s"] <= end_s)
    ].copy()

    if rt.empty:
        raise ValueError("Selected runtime window is empty.")

    rt["plot_time_s"] = rt["time_s"] - start_s
    mt["plot_time_s"] = mt["time_s"] - start_s

    return rt, mt


def add_panel_letter(ax, letter):
    ax.text(
        -0.08,
        1.05,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
    )


def add_state_background(ax):
    ax.axhspan(-0.5, 0.5, color=COLOR_REST_BAND, zorder=0)
    ax.axhspan(0.5, 1.5, color=COLOR_POSITIONING_BAND, zorder=0)
    ax.axhspan(1.5, 2.5, color=COLOR_ACTIVE_BAND, zorder=0)
    ax.axhspan(2.5, 3.5, color=COLOR_CALIBRATING_BAND, zorder=0)


def command_legend_handles():
    return [
        Patch(facecolor=COLOR_REST_BAND, edgecolor="none", label="REST"),
        Patch(facecolor=COLOR_POSITIONING_BAND, edgecolor="none", label="POSITIONING"),
        Patch(facecolor=COLOR_ACTIVE_BAND, edgecolor="none", label="ACTIVE"),
        Patch(facecolor=COLOR_CALIBRATING_BAND, edgecolor="none", label="CALIBRATING"),
    ]


def make_reward_step_trace(rt):
    """
    Create a continuous step trace for reward delivery.

    reward_delivered can stay high for multiple runtime samples.
    This function keeps that as a normal step signal:
    0 = no reward logged
    1 = reward logged
    """
    if "reward_delivered" not in rt.columns:
        return np.zeros(len(rt))

    return rt["reward_delivered"].fillna(0).astype(int).values


# ============================================================
# PLOTTING
# ============================================================

def plot_runtime_overview(runtime, motor, start_s, end_s):
    rt, mt = slice_window(runtime, motor, start_s, end_s)

    state_num = state_to_numeric(rt["trial_state"])
    reward_trace = make_reward_step_trace(rt)

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(11, 8.5),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 2.2, 1.3, 1, 0.9]},
    )

    # ========================================================
    # PANEL A: Trial states
    # ========================================================

    ax = axes[0]

    add_state_background(ax)

    ax.step(
        rt["plot_time_s"],
        state_num,
        where="post",
        color=COLOR_STATE_LINE,
        linewidth=1.6,
        zorder=2,
    )

    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels([
        "REST",
        "POSITIONING",
        "ACTIVE",
        "CALIBRATING",
    ])

    ax.set_ylabel("State")
    ax.set_ylim(-0.5, 3.5)

    add_panel_letter(ax, "A")

    # ========================================================
    # PANEL B: Motor and target positions
    # ========================================================

    ax = axes[1]

    ax.step(
        rt["plot_time_s"],
        rt["motor_pos"],
        where="post",
        color=COLOR_MOTOR,
        linewidth=2,
        label="Motor position",
    )

    if "target_pos" in rt.columns:
        ax.step(
            rt["plot_time_s"],
            rt["target_pos"],
            where="post",
            linestyle="--",
            linewidth=2,
            color=COLOR_TARGET,
            label="Target position",
        )

    if not mt.empty:
        forward = mt[mt["step_dir"] == 1]
        backward = mt[mt["step_dir"] == -1]

        ax.scatter(
            forward["plot_time_s"],
            forward["step_pos"],
            s=25,
            color=COLOR_FORWARD,
            zorder=3,
            label="Forward step",
        )

        ax.scatter(
            backward["plot_time_s"],
            backward["step_pos"],
            s=25,
            color=COLOR_BACKWARD,
            zorder=3,
            label="Backward step",
        )

    ax.set_ylabel("Position")
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    add_panel_letter(ax, "B")

    # ========================================================
    # PANEL C: Decoder output
    # ========================================================

    ax = axes[2]

    if "decision" in rt.columns:
        ax.step(
            rt["plot_time_s"],
            rt["decision"],
            where="post",
            color=COLOR_DECODER,
            linewidth=1.5,
        )

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)

    ax.set_ylabel("Decoder\noutput")
    ax.set_ylim(-1.1, 1.1)

    add_panel_letter(ax, "C")

    # ========================================================
    # PANEL D: Commands
    # ========================================================

    ax = axes[3]

    cmd_times = rt["plot_time_s"].values
    cmds = rt["cmd"].astype(str).values

    for t, cmd in zip(cmd_times, cmds):
        if cmd == "F":
            ax.vlines(t, 0, 1, color=COLOR_CMD_F, linewidth=1.5)
        elif cmd == "B":
            ax.vlines(t, -1, 0, color=COLOR_CMD_B, linewidth=1.5)
        elif cmd.startswith("G"):
            ax.vlines(t, -0.5, 0.5, color=COLOR_CMD_G, linewidth=1.5)

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)

    ax.set_ylim(-1.2, 1.2)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["B", "-", "F"])
    ax.set_ylabel("Command")

    add_panel_letter(ax, "D")

    # ========================================================
    # PANEL E: Reward delivery
    # ========================================================

    ax = axes[4]

    ax.step(
        rt["plot_time_s"],
        reward_trace,
        where="post",
        color=COLOR_REWARD,
        linewidth=2,
    )

    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No", "Yes"])
    ax.set_ylabel("Reward")
    ax.set_xlabel("Time within selected window (s)")

    add_panel_letter(ax, "E")

    # ========================================================
    # FINAL LAYOUT
    # ========================================================

    fig.suptitle(
        "Synchronized runtime overview during closed-loop BMI operation",
        fontsize=15,
        y=0.98,
    )

    # Optional: state legend underneath figure.
    axes[0].legend(
        handles=command_legend_handles(),
        loc="upper right",
        frameon=False,
        fontsize=8,
        ncol=2,
    )

    fig.tight_layout(rect=[0.03, 0.03, 1, 0.95])

    return fig


# ============================================================
# MAIN
# ============================================================

def main():
    runtime, motor = load_tables()

    start_s, end_s = choose_window(runtime)

    print(f"[INFO] Window: {start_s:.2f} - {end_s:.2f} s")

    fig = plot_runtime_overview(runtime, motor, start_s, end_s)

    if SAVE_FIGURE:
        out_png = OUTPUT_DIR / f"{DATASET_NAME}_runtime_overview_clean_reward.png"
        out_pdf = OUTPUT_DIR / f"{DATASET_NAME}_runtime_overview_clean_reward.pdf"

        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_pdf, bbox_inches="tight")

        print("[INFO] Saved:")
        print(out_png)
        print(out_pdf)

    plt.show()


if __name__ == "__main__":
    main()