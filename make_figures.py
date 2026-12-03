import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "project/final_results.csv"
OUTPUT_DIR = "project/figures"

DANGER_RADIUS = 0.06

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_FILE
)

print("\n==============================================")
print(" MAKING PROJECT FIGURES")
print("==============================================")

print(f"Rows loaded: {len(df)}")


controller_order = [
    "uniform",
    "goal",
    "risk"
]

controller_labels = {
    "uniform": "Uniform Fine",
    "goal": "Goal-Aware",
    "risk": "Risk-Aware"
}


# ============================================================
# HELPER
# ============================================================

def subset(regime, controller):

    return (
        df[
            (df["regime"] == regime)
            & (df["controller"] == controller)
        ]
        .sort_values("trial")
        .reset_index(drop=True)
    )


# ============================================================
# FIGURE 1
# CONTROL STEPS
# ============================================================

equal_means = []

stress_means = []

for controller in controller_order:

    equal_data = subset(
        "equal",
        controller
    )

    stress_data = subset(
        "stress",
        controller
    )

    equal_means.append(
        equal_data["steps"].mean()
    )

    stress_means.append(
        stress_data["steps"].mean()
    )


x = np.arange(
    len(controller_order)
)

width = 0.34


fig, ax = plt.subplots(
    figsize=(8, 5)
)


bars1 = ax.bar(
    x - width / 2,
    equal_means,
    width,
    label="Equal uncertainty"
)

bars2 = ax.bar(
    x + width / 2,
    stress_means,
    width,
    label="Stress condition"
)


ax.set_ylabel(
    "Average control steps"
)

ax.set_title(
    "Adaptive Precision Reduces Control Updates"
)

ax.set_xticks(
    x
)

ax.set_xticklabels([
    controller_labels[c]
    for c in controller_order
])

ax.legend()

ax.set_ylim(
    0,
    max(equal_means) * 1.25
)


for bars in [
    bars1,
    bars2
]:

    for bar in bars:

        height = (
            bar.get_height()
        )

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            height + 0.3,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9
        )


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure1_control_steps.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure1_control_steps.pdf"
    )
)

plt.close(fig)


# ============================================================
# FIGURE 2
# SAFETY VIOLATION RATE
# ============================================================

stress_violation_rates = []

for controller in controller_order:

    data = subset(
        "stress",
        controller
    )

    rate = (
        data["violation"].mean()
        * 100
    )

    stress_violation_rates.append(
        rate
    )


fig, ax = plt.subplots(
    figsize=(8, 5)
)


bars = ax.bar(
    np.arange(
        len(controller_order)
    ),
    stress_violation_rates
)


ax.set_ylabel(
    "Danger-zone violation rate (%)"
)

ax.set_title(
    "Safety Under Elevated Coarse-Control Uncertainty"
)

ax.set_xticks(
    np.arange(
        len(controller_order)
    )
)

ax.set_xticklabels([
    controller_labels[c]
    for c in controller_order
])


ax.set_ylim(
    0,
    max(
        max(stress_violation_rates)
        * 1.5,
        7
    )
)


for bar, value in zip(
    bars,
    stress_violation_rates
):

    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        value + 0.15,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=10
    )


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure2_violation_rate.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure2_violation_rate.pdf"
    )
)

plt.close(fig)


# ============================================================
# FIGURE 3
# SAFETY VS EFFICIENCY
# ============================================================

stress_steps = []

stress_violations = []


for controller in controller_order:

    data = subset(
        "stress",
        controller
    )

    stress_steps.append(
        data["steps"].mean()
    )

    stress_violations.append(
        data["violation"].mean()
        * 100
    )


fig, ax = plt.subplots(
    figsize=(8, 5)
)


for controller, steps, violations in zip(
    controller_order,
    stress_steps,
    stress_violations
):

    ax.scatter(
        steps,
        violations,
        s=130
    )

    ax.annotate(
        controller_labels[
            controller
        ],
        (
            steps,
            violations
        ),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=10
    )


ax.set_xlabel(
    "Average control steps"
)

ax.set_ylabel(
    "Danger-zone violation rate (%)"
)

ax.set_title(
    "Safety-Efficiency Tradeoff"
)


ax.set_ylim(
    -0.5,
    max(
        max(stress_violations)
        * 1.4,
        6
    )
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure3_safety_efficiency.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure3_safety_efficiency.pdf"
    )
)

plt.close(fig)


# ============================================================
# FIGURE 4
# FAILURE CASES
# ============================================================

goal_stress = subset(
    "stress",
    "goal"
)

risk_stress = subset(
    "stress",
    "risk"
)

uniform_stress = subset(
    "stress",
    "uniform"
)


violation_trials = (
    goal_stress[
        goal_stress["violation"]
    ]["trial"]
    .astype(int)
    .tolist()
)


print(
    f"Goal-aware violation trials: "
    f"{violation_trials}"
)


if len(violation_trials) > 0:

    goal_values = []

    risk_values = []

    uniform_values = []


    for trial in violation_trials:

        goal_values.append(
            goal_stress[
                goal_stress["trial"]
                == trial
            ]["minimum_clearance"]
            .iloc[0]
        )

        risk_values.append(
            risk_stress[
                risk_stress["trial"]
                == trial
            ]["minimum_clearance"]
            .iloc[0]
        )

        uniform_values.append(
            uniform_stress[
                uniform_stress["trial"]
                == trial
            ]["minimum_clearance"]
            .iloc[0]
        )


    x = np.arange(
        len(violation_trials)
    )

    width = 0.25


    fig, ax = plt.subplots(
        figsize=(9, 5)
    )


    ax.bar(
        x - width,
        uniform_values,
        width,
        label="Uniform Fine"
    )

    ax.bar(
        x,
        goal_values,
        width,
        label="Goal-Aware"
    )

    ax.bar(
        x + width,
        risk_values,
        width,
        label="Risk-Aware"
    )


    ax.axhline(
        y=DANGER_RADIUS,
        linestyle="--",
        linewidth=2,
        label="Danger threshold"
    )


    ax.set_ylabel(
        "Minimum clearance"
    )

    ax.set_xlabel(
        "Held-out trial"
    )

    ax.set_title(
        "Goal-Aware Safety Failures Under Stress"
    )


    ax.set_xticks(
        x
    )

    ax.set_xticklabels([
        str(t)
        for t in violation_trials
    ])


    ax.legend()


    fig.tight_layout()


    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            "figure4_failure_cases.png"
        ),
        dpi=300
    )

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            "figure4_failure_cases.pdf"
        )
    )

    plt.close(fig)


# ============================================================
# FIGURE 5
# CLEARANCE DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)


clearance_data = [
    subset(
        "stress",
        controller
    )["minimum_clearance"]
    .to_numpy()

    for controller
    in controller_order
]


ax.boxplot(
    clearance_data,
    labels=[
        controller_labels[c]
        for c in controller_order
    ],
    showfliers=True
)


ax.axhline(
    y=DANGER_RADIUS,
    linestyle="--",
    linewidth=2,
    label="Danger threshold"
)


ax.set_ylabel(
    "Minimum clearance"
)

ax.set_title(
    "Distribution of Minimum Clearance Under Stress"
)

ax.legend()


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure5_clearance_distribution.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure5_clearance_distribution.pdf"
    )
)

plt.close(fig)


# ============================================================
# FINISH
# ============================================================

print("\nCreated:")

for filename in sorted(
    os.listdir(
        OUTPUT_DIR
    )
):

    print(
        f"  {filename}"
    )


print("\n==============================================")
print(" FIGURE GENERATION COMPLETE")
print("==============================================\n")
