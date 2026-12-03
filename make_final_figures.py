import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "project/final_results.csv"
OUTPUT_DIR = "project/final_figures"

DANGER_RADIUS = 0.06

CONTROLLERS = [
    "uniform",
    "goal",
    "risk"
]

LABELS = {
    "uniform": "Uniform Fine",
    "goal": "Goal-Aware",
    "risk": "Risk-Aware"
}

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("\n================================================")
print(" MAKING FINAL PRESENTATION FIGURES")
print("================================================")
print(f"Rows loaded: {len(df)}")


def get_data(regime, controller):

    return (
        df[
            (df["regime"] == regime)
            & (df["controller"] == controller)
        ]
        .sort_values("trial")
        .reset_index(drop=True)
    )


# ============================================================
# WILSON BINOMIAL CONFIDENCE INTERVAL
# ============================================================

def wilson_interval(successes, n, confidence=0.95):

    z = norm.ppf(
        1 - (1 - confidence) / 2
    )

    p = successes / n

    denominator = (
        1 + z ** 2 / n
    )

    center = (
        p
        + z ** 2 / (2 * n)
    ) / denominator

    half_width = (
        z
        * np.sqrt(
            p * (1 - p) / n
            + z ** 2 / (4 * n ** 2)
        )
        / denominator
    )

    return (
        center - half_width,
        center + half_width
    )


# ============================================================
# FIGURE A
# CONTROLLER CONCEPT
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 5.5)
)

ax.set_xlim(0, 10)
ax.set_ylim(0, 10)

ax.axis("off")


# ------------------------------------------------------------
# Title
# ------------------------------------------------------------

ax.text(
    5,
    9.5,
    "Three Precision Allocation Strategies",
    ha="center",
    va="center",
    fontsize=22,
    fontweight="bold"
)


# ------------------------------------------------------------
# Geometry positions
# ------------------------------------------------------------

start_x = 1.0
target_x = 9.0

vessel_x = 5.2

rows = [
    (7.3, "Uniform Fine"),
    (4.7, "Goal-Aware"),
    (2.1, "Predictive Risk-Aware")
]


for y, label in rows:

    # Start
    ax.scatter(
        start_x,
        y,
        s=150
    )

    # Target
    ax.scatter(
        target_x,
        y,
        s=180,
        marker="*"
    )

    # Path
    ax.plot(
        [start_x, target_x],
        [y, y],
        linewidth=3,
        alpha=0.35
    )

    # Labels
    ax.text(
        0.15,
        y,
        label,
        fontsize=14,
        va="center",
        fontweight="bold"
    )


# ------------------------------------------------------------
# Uniform fine annotations
# ------------------------------------------------------------

ax.text(
    5,
    7.65,
    "Fine control everywhere",
    ha="center",
    fontsize=12
)

for x in np.linspace(
    start_x + 0.5,
    target_x - 0.5,
    13
):

    ax.scatter(
        x,
        7.3,
        s=25
    )


# ------------------------------------------------------------
# Goal-aware
# ------------------------------------------------------------

ax.text(
    3.8,
    5.05,
    "Coarse",
    ha="center",
    fontsize=12
)

ax.text(
    7.9,
    5.05,
    "Fine near target",
    ha="center",
    fontsize=12
)

for x in np.linspace(
    start_x + 0.7,
    6.5,
    6
):

    ax.scatter(
        x,
        4.7,
        s=50
    )

for x in np.linspace(
    6.8,
    target_x - 0.3,
    7
):

    ax.scatter(
        x,
        4.7,
        s=20
    )


# ------------------------------------------------------------
# Risk-aware
# ------------------------------------------------------------

ax.text(
    2.8,
    2.45,
    "Coarse",
    ha="center",
    fontsize=12
)

ax.text(
    5.2,
    2.75,
    "Fine near risk",
    ha="center",
    fontsize=12
)

ax.text(
    8.0,
    2.45,
    "Fine near target",
    ha="center",
    fontsize=12
)


# Critical anatomy
ax.scatter(
    vessel_x,
    2.1,
    s=450,
    marker="o",
    facecolors="none",
    edgecolors="black",
    linewidths=2
)

ax.text(
    vessel_x,
    1.35,
    "Critical anatomy",
    ha="center",
    fontsize=11
)


for x in [
    1.8,
    2.7,
    3.6
]:

    ax.scatter(
        x,
        2.1,
        s=50
    )


for x in [
    4.3,
    4.7,
    5.1,
    5.5,
    5.9
]:

    ax.scatter(
        x,
        2.1,
        s=20
    )


for x in [
    6.5,
    7.1
]:

    ax.scatter(
        x,
        2.1,
        s=50
    )


for x in [
    7.6,
    8.0,
    8.4,
    8.7
]:

    ax.scatter(
        x,
        2.1,
        s=20
    )


ax.text(
    start_x,
    0.6,
    "START",
    ha="center",
    fontsize=11
)

ax.text(
    target_x,
    0.6,
    "TARGET",
    ha="center",
    fontsize=11
)


fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_A_controller_concept.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_A_controller_concept.pdf"
    ),
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE B
# EFFICIENCY UNDER STRESS
# ============================================================

stress_steps = []

stress_std = []


for controller in CONTROLLERS:

    d = get_data(
        "stress",
        controller
    )

    stress_steps.append(
        d["steps"].mean()
    )

    stress_std.append(
        d["steps"].std(ddof=1)
    )


x = np.arange(
    len(CONTROLLERS)
)


fig, ax = plt.subplots(
    figsize=(9, 6)
)


bars = ax.bar(
    x,
    stress_steps,
    width=0.62
)


ax.set_xticks(x)

ax.set_xticklabels(
    [
        LABELS[c]
        for c in CONTROLLERS
    ],
    fontsize=12
)


ax.set_ylabel(
    "Average control steps",
    fontsize=13
)


ax.set_title(
    "Adaptive Precision Reduces Control Updates",
    fontsize=18,
    fontweight="bold"
)


ax.set_ylim(
    0,
    22
)


for bar, value in zip(
    bars,
    stress_steps
):

    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        value + 0.35,
        f"{value:.2f}",
        ha="center",
        fontsize=13,
        fontweight="bold"
    )


# Add reductions relative to uniform
uniform_steps = stress_steps[0]


goal_reduction = (
    (uniform_steps - stress_steps[1])
    / uniform_steps
    * 100
)

risk_reduction = (
    (uniform_steps - stress_steps[2])
    / uniform_steps
    * 100
)


ax.text(
    1,
    stress_steps[1] / 2,
    f"-{goal_reduction:.1f}%",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold"
)

ax.text(
    2,
    stress_steps[2] / 2,
    f"-{risk_reduction:.1f}%",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold"
)


ax.text(
    0.99,
    0.02,
    "100 held-out trials per controller",
    transform=ax.transAxes,
    ha="right",
    fontsize=10
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_B_efficiency.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_B_efficiency.pdf"
    )
)

plt.close(fig)


# ============================================================
# FIGURE C
# SAFETY + 95% WILSON CONFIDENCE INTERVALS
# ============================================================

rates = []

lower_errors = []

upper_errors = []

counts = []


for controller in CONTROLLERS:

    d = get_data(
        "stress",
        controller
    )

    violations = int(
        d["violation"].sum()
    )

    n = len(d)

    rate = (
        violations / n
    )

    lower, upper = wilson_interval(
        violations,
        n
    )

    rates.append(
        rate * 100
    )

    lower_error = max(
    0.0,
    (rate - lower) * 100
    )

    upper_error = max(
    0.0,
    (upper - rate) * 100
    )

    lower_errors.append(
    lower_error
    )

    upper_errors.append(
    upper_error
    )

    counts.append(
        violations
    )


fig, ax = plt.subplots(
    figsize=(9, 6)
)


x = np.arange(
    len(CONTROLLERS)
)


bars = ax.bar(
    x,
    rates,
    width=0.62
)


ax.errorbar(
    x,
    rates,
    yerr=np.array([
        lower_errors,
        upper_errors
    ]),
    fmt="none",
    capsize=8,
    linewidth=2
)


ax.set_xticks(x)

ax.set_xticklabels(
    [
        LABELS[c]
        for c in CONTROLLERS
    ],
    fontsize=12
)


ax.set_ylabel(
    "Danger-zone violation rate (%)",
    fontsize=13
)


ax.set_title(
    "Observed Safety Under Elevated Uncertainty",
    fontsize=18,
    fontweight="bold"
)


ax.set_ylim(
    0,
    13
)


for bar, rate, count in zip(
    bars,
    rates,
    counts
):

    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        rate + 0.6,
        f"{count}/100\n({rate:.0f}%)",
        ha="center",
        fontsize=12,
        fontweight="bold"
    )


ax.text(
    0.99,
    0.02,
    "Error bars: 95% Wilson confidence intervals",
    transform=ax.transAxes,
    ha="right",
    fontsize=10
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_C_safety_ci.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_C_safety_ci.pdf"
    )
)

plt.close(fig)


# ============================================================
# FIGURE D
# FIVE HELD-OUT SAFETY FAILURES
# ============================================================

goal = get_data(
    "stress",
    "goal"
)

risk = get_data(
    "stress",
    "risk"
)

uniform = get_data(
    "stress",
    "uniform"
)


violation_trials = (
    goal[
        goal["violation"]
    ]["trial"]
    .astype(int)
    .tolist()
)


goal_values = []
risk_values = []
uniform_values = []


for trial in violation_trials:

    goal_values.append(
        goal[
            goal["trial"] == trial
        ]["minimum_clearance"]
        .iloc[0]
    )

    risk_values.append(
        risk[
            risk["trial"] == trial
        ]["minimum_clearance"]
        .iloc[0]
    )

    uniform_values.append(
        uniform[
            uniform["trial"] == trial
        ]["minimum_clearance"]
        .iloc[0]
    )


x = np.arange(
    len(violation_trials)
)

width = 0.24


fig, ax = plt.subplots(
    figsize=(10, 6)
)


bars_uniform = ax.bar(
    x - width,
    uniform_values,
    width,
    label="Uniform Fine"
)

bars_goal = ax.bar(
    x,
    goal_values,
    width,
    label="Goal-Aware"
)

bars_risk = ax.bar(
    x + width,
    risk_values,
    width,
    label="Risk-Aware"
)


ax.axhline(
    DANGER_RADIUS,
    linestyle="--",
    linewidth=2,
    label="Danger threshold = 0.06"
)


ax.set_xticks(x)

ax.set_xticklabels(
    [
        str(t)
        for t in violation_trials
    ],
    fontsize=12
)


ax.set_xlabel(
    "Held-out trial",
    fontsize=13
)

ax.set_ylabel(
    "Minimum clearance",
    fontsize=13
)


ax.set_title(
    "Risk Awareness Prevented the Five Observed Goal-Aware Incursions",
    fontsize=17,
    fontweight="bold"
)


ax.set_ylim(
    0.045,
    0.085
)


ax.legend(
    fontsize=10,
    ncol=2
)


# ------------------------------------------------------------
# Label goal-aware failures
# ------------------------------------------------------------

for bar, value in zip(
    bars_goal,
    goal_values
):

    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        value - 0.001,
        f"{value:.3f}",
        ha="center",
        va="top",
        fontsize=9
    )


ax.text(
    0.99,
    0.02,
    "Exact paired McNemar p = 0.0625",
    transform=ax.transAxes,
    ha="right",
    fontsize=10
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_D_failure_cases.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_D_failure_cases.pdf"
    )
)

plt.close(fig)


# ============================================================
# FINISH
# ============================================================

print("\nViolation trials:")
print(violation_trials)

print("\nCreated final figures:")

for filename in sorted(
    os.listdir(
        OUTPUT_DIR
    )
):

    print(
        f"  {filename}"
    )


print("\n================================================")
print(" FINAL FIGURES COMPLETE")
print("================================================\n")
