import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import norm


# ============================================================
# FILES
# ============================================================

FINAL_FILE = "project/final_results.csv"
SWEEP_FILE = "project/risk_sweep_results.csv"
PAIRED_FILE = "project/paired_results.csv"

OUTPUT_DIR = "project/presentation_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

final_df = pd.read_csv(FINAL_FILE)
sweep_df = pd.read_csv(SWEEP_FILE)
paired_df = pd.read_csv(PAIRED_FILE)

print("\n============================================================")
print(" PRESENTATION DATA ANALYSIS")
print("============================================================")

print(f"Final rows:   {len(final_df)}")
print(f"Sweep rows:   {len(sweep_df)}")
print(f"Paired rows:  {len(paired_df)}")


# ============================================================
# CONSTANTS
# ============================================================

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

REGIMES = [
    "equal",
    "stress"
]

DANGER_RADIUS = 0.06


# ============================================================
# HELPERS
# ============================================================

def subset(regime, controller):

    return (
        final_df[
            (final_df["regime"] == regime)
            & (final_df["controller"] == controller)
        ]
        .sort_values("trial")
        .reset_index(drop=True)
    )


def mean_ci(values, confidence=0.95):

    values = np.asarray(values)

    n = len(values)

    mean = np.mean(values)

    sem = stats.sem(values)

    ci = stats.t.interval(
        confidence,
        df=n - 1,
        loc=mean,
        scale=sem
    )

    return mean, ci[0], ci[1]


def wilson_interval(events, n, confidence=0.95):

    z = norm.ppf(
        1 - (1 - confidence) / 2
    )

    p = events / n

    denominator = (
        1 + z ** 2 / n
    )

    center = (
        p
        + z ** 2 / (2 * n)
    ) / denominator

    half = (
        z
        * np.sqrt(
            p * (1 - p) / n
            + z ** 2 / (4 * n ** 2)
        )
        / denominator
    )

    return (
        max(0.0, center - half),
        min(1.0, center + half)
    )


# ============================================================
# 1. MASTER DESCRIPTIVE TABLE
# ============================================================

rows = []

metrics = [
    "steps",
    "minimum_clearance",
    "final_error",
    "path_length",
    "fine_steps",
    "coarse_steps"
]


for regime in REGIMES:

    for controller in CONTROLLERS:

        d = subset(
            regime,
            controller
        )

        row = {
            "regime": regime,
            "controller": controller,
            "n": len(d),
            "success_rate_percent":
                d["success"].mean() * 100,
            "violations":
                int(d["violation"].sum()),
            "violation_rate_percent":
                d["violation"].mean() * 100
        }


        for metric in metrics:

            values = (
                d[metric]
                .to_numpy()
            )

            mean, ci_low, ci_high = (
                mean_ci(values)
            )

            row[
                f"{metric}_mean"
            ] = mean

            row[
                f"{metric}_sd"
            ] = np.std(
                values,
                ddof=1
            )

            row[
                f"{metric}_median"
            ] = np.median(
                values
            )

            row[
                f"{metric}_q25"
            ] = np.percentile(
                values,
                25
            )

            row[
                f"{metric}_q75"
            ] = np.percentile(
                values,
                75
            )

            row[
                f"{metric}_min"
            ] = np.min(
                values
            )

            row[
                f"{metric}_max"
            ] = np.max(
                values
            )

            row[
                f"{metric}_ci95_low"
            ] = ci_low

            row[
                f"{metric}_ci95_high"
            ] = ci_high


        rows.append(row)


master = pd.DataFrame(rows)

master.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "master_descriptive_statistics.csv"
    ),
    index=False
)


# ============================================================
# 2. SAFETY CONFIDENCE INTERVAL TABLE
# ============================================================

safety_rows = []


for controller in CONTROLLERS:

    d = subset(
        "stress",
        controller
    )

    events = int(
        d["violation"].sum()
    )

    n = len(d)

    lower, upper = wilson_interval(
        events,
        n
    )

    safety_rows.append({
        "controller":
            LABELS[controller],

        "violations":
            events,

        "trials":
            n,

        "observed_rate_percent":
            events / n * 100,

        "wilson_95_low_percent":
            lower * 100,

        "wilson_95_high_percent":
            upper * 100
    })


safety_ci = pd.DataFrame(
    safety_rows
)

safety_ci.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "safety_confidence_intervals.csv"
    ),
    index=False
)


# ============================================================
# 3. CLEARANCE TAIL ANALYSIS
# ============================================================

tail_rows = []


for controller in CONTROLLERS:

    d = subset(
        "stress",
        controller
    )

    clearance = (
        d["minimum_clearance"]
        .to_numpy()
    )

    row = {
        "controller":
            LABELS[controller],

        "minimum":
            np.min(clearance),

        "p01":
            np.percentile(
                clearance,
                1
            ),

        "p05":
            np.percentile(
                clearance,
                5
            ),

        "p10":
            np.percentile(
                clearance,
                10
            ),

        "median":
            np.median(
                clearance
            ),

        "mean":
            np.mean(
                clearance
            )
    }


    for threshold in [
        0.05,
        0.055,
        0.06,
        0.065,
        0.07,
        0.075
    ]:

        count = np.sum(
            clearance < threshold
        )

        row[
            f"n_below_{threshold}"
        ] = int(count)

        row[
            f"percent_below_{threshold}"
        ] = (
            count
            / len(clearance)
            * 100
        )


    tail_rows.append(row)


tail_table = pd.DataFrame(
    tail_rows
)

tail_table.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "clearance_tail_analysis.csv"
    ),
    index=False
)


# ============================================================
# 4. PAIRED EFFICIENCY EFFECTS
# ============================================================

effect_rows = []


for regime in REGIMES:

    uniform = subset(
        regime,
        "uniform"
    )

    for controller in [
        "goal",
        "risk"
    ]:

        adaptive = subset(
            regime,
            controller
        )

        difference = (
            uniform["steps"].to_numpy()
            - adaptive["steps"].to_numpy()
        )

        mean_diff, low, high = (
            mean_ci(difference)
        )

        dz = (
            np.mean(difference)
            / np.std(
                difference,
                ddof=1
            )
        )

        reduction = (
            mean_diff
            / uniform["steps"].mean()
            * 100
        )

        ttest = stats.ttest_rel(
            uniform["steps"],
            adaptive["steps"]
        )


        effect_rows.append({
            "regime":
                regime,

            "comparison":
                f"Uniform vs {LABELS[controller]}",

            "uniform_mean_steps":
                uniform["steps"].mean(),

            "adaptive_mean_steps":
                adaptive["steps"].mean(),

            "mean_steps_saved":
                mean_diff,

            "ci95_low":
                low,

            "ci95_high":
                high,

            "percent_reduction":
                reduction,

            "cohens_dz":
                dz,

            "paired_t_p":
                ttest.pvalue
        })


effects = pd.DataFrame(
    effect_rows
)

effects.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "paired_efficiency_effects.csv"
    ),
    index=False
)


# ============================================================
# 5. STRESS FAILURE CASE TABLE
# ============================================================

goal = subset(
    "stress",
    "goal"
)

risk = subset(
    "stress",
    "risk"
)

uniform = subset(
    "stress",
    "uniform"
)


failure_trials = (
    goal[
        goal["violation"]
    ]["trial"]
    .astype(int)
    .tolist()
)


failure_rows = []


for trial in failure_trials:

    g = goal[
        goal["trial"] == trial
    ].iloc[0]

    r = risk[
        risk["trial"] == trial
    ].iloc[0]

    u = uniform[
        uniform["trial"] == trial
    ].iloc[0]


    failure_rows.append({
        "trial":
            trial,

        "task_seed":
            int(g["task_seed"]),

        "goal_clearance":
            g["minimum_clearance"],

        "risk_clearance":
            r["minimum_clearance"],

        "uniform_clearance":
            u["minimum_clearance"],

        "goal_steps":
            int(g["steps"]),

        "risk_steps":
            int(r["steps"]),

        "uniform_steps":
            int(u["steps"]),

        "goal_final_error":
            g["final_error"],

        "risk_final_error":
            r["final_error"],

        "uniform_final_error":
            u["final_error"],

        "goal_path":
            g["path_length"],

        "risk_path":
            r["path_length"],

        "uniform_path":
            u["path_length"],

        "goal_fine_steps":
            int(g["fine_steps"]),

        "goal_coarse_steps":
            int(g["coarse_steps"]),

        "risk_fine_steps":
            int(r["fine_steps"]),

        "risk_coarse_steps":
            int(r["coarse_steps"])
    })


failure_table = pd.DataFrame(
    failure_rows
)

failure_table.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "five_failure_cases.csv"
    ),
    index=False
)


# ============================================================
# 6. MODE ALLOCATION FIGURE
# ============================================================

fine_means = []
coarse_means = []


for controller in CONTROLLERS:

    d = subset(
        "stress",
        controller
    )

    fine_means.append(
        d["fine_steps"].mean()
    )

    coarse_means.append(
        d["coarse_steps"].mean()
    )


x = np.arange(
    len(CONTROLLERS)
)


fig, ax = plt.subplots(
    figsize=(9, 6)
)


ax.bar(
    x,
    coarse_means,
    label="Coarse-control steps"
)


ax.bar(
    x,
    fine_means,
    bottom=coarse_means,
    label="Fine-control steps"
)


ax.set_xticks(x)

ax.set_xticklabels([
    LABELS[c]
    for c in CONTROLLERS
])


ax.set_ylabel(
    "Average control steps"
)

ax.set_title(
    "Where Does Each Controller Spend Precision?"
)


ax.legend()


for i in range(
    len(CONTROLLERS)
):

    total = (
        fine_means[i]
        + coarse_means[i]
    )

    ax.text(
        i,
        total + 0.3,
        f"{total:.2f}",
        ha="center",
        fontweight="bold"
    )


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_mode_allocation.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_mode_allocation.pdf"
    )
)

plt.close(fig)


# ============================================================
# 7. PAIRED STEP DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


stress_uniform = subset(
    "stress",
    "uniform"
)

stress_goal = subset(
    "stress",
    "goal"
)

stress_risk = subset(
    "stress",
    "risk"
)


ax.boxplot(
    [
        stress_uniform["steps"],
        stress_goal["steps"],
        stress_risk["steps"]
    ],
    labels=[
        "Uniform Fine",
        "Goal-Aware",
        "Risk-Aware"
    ],
    showfliers=True
)


ax.set_ylabel(
    "Control steps"
)

ax.set_title(
    "Control-Step Distribution Across 100 Held-Out Trials"
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_step_distribution.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_step_distribution.pdf"
    )
)

plt.close(fig)


# ============================================================
# 8. CLEARANCE EMPIRICAL CDF
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


for controller in CONTROLLERS:

    d = subset(
        "stress",
        controller
    )

    values = np.sort(
        d[
            "minimum_clearance"
        ].to_numpy()
    )

    y = (
        np.arange(
            1,
            len(values) + 1
        )
        / len(values)
    )

    ax.plot(
        values,
        y,
        linewidth=2,
        label=LABELS[controller]
    )


ax.axvline(
    DANGER_RADIUS,
    linestyle="--",
    linewidth=2,
    label="Danger threshold"
)


ax.set_xlabel(
    "Minimum clearance"
)

ax.set_ylabel(
    "Fraction of trials"
)

ax.set_title(
    "Lower-Tail Safety Behavior Under Stress"
)


ax.legend()


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_clearance_ecdf.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_clearance_ecdf.pdf"
    )
)

plt.close(fig)


# ============================================================
# 9. INITIAL DISTANCE VS CONTROL STEPS
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


for controller in CONTROLLERS:

    d = subset(
        "stress",
        controller
    )

    ax.scatter(
        d["initial_distance"],
        d["steps"],
        alpha=0.65,
        label=LABELS[controller]
    )


ax.set_xlabel(
    "Initial start-to-target distance"
)

ax.set_ylabel(
    "Control steps"
)

ax.set_title(
    "Control Effort Across Task Distances"
)


ax.legend()


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_distance_vs_steps.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_distance_vs_steps.pdf"
    )
)

plt.close(fig)


# ============================================================
# 10. FINAL ERROR DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


ax.boxplot(
    [
        stress_uniform["final_error"],
        stress_goal["final_error"],
        stress_risk["final_error"]
    ],
    labels=[
        "Uniform Fine",
        "Goal-Aware",
        "Risk-Aware"
    ],
    showfliers=True
)


ax.set_ylabel(
    "Final position error"
)

ax.set_title(
    "Terminal Accuracy Under Stress"
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_final_error.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_final_error.pdf"
    )
)

plt.close(fig)


# ============================================================
# 11. PATH LENGTH DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)


ax.boxplot(
    [
        stress_uniform["path_length"],
        stress_goal["path_length"],
        stress_risk["path_length"]
    ],
    labels=[
        "Uniform Fine",
        "Goal-Aware",
        "Risk-Aware"
    ],
    showfliers=True
)


ax.set_ylabel(
    "Path length"
)

ax.set_title(
    "Trajectory Length Under Elevated Uncertainty"
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_path_length.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_path_length.pdf"
    )
)

plt.close(fig)


# ============================================================
# 12. UNCERTAINTY SWEEP SUMMARY
# ============================================================

sweep_summary = (
    sweep_df
    .groupby(
        [
            "coarse_noise_std",
            "controller"
        ]
    )
    .agg(
        success_rate=(
            "success",
            "mean"
        ),
        mean_steps=(
            "steps",
            "mean"
        ),
        mean_clearance=(
            "minimum_clearance",
            "mean"
        ),
        violation_rate=(
            "violation",
            "mean"
        ),
        mean_final_error=(
            "final_error",
            "mean"
        )
    )
    .reset_index()
)


sweep_summary[
    "success_rate"
] *= 100

sweep_summary[
    "violation_rate"
] *= 100


sweep_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "uncertainty_sweep_summary.csv"
    ),
    index=False
)


# ------------------------------------------------------------
# Sweep safety plot
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(9, 6)
)


for controller in CONTROLLERS:

    d = sweep_summary[
        sweep_summary[
            "controller"
        ] == controller
    ]

    ax.plot(
        d["coarse_noise_std"],
        d["violation_rate"],
        marker="o",
        linewidth=2,
        label=LABELS[controller]
    )


ax.set_xlabel(
    "Coarse-control uncertainty"
)

ax.set_ylabel(
    "Observed violation rate (%)"
)

ax.set_title(
    "Exploratory Safety Sweep Across Uncertainty"
)


ax.legend()


fig.tight_layout()


fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_uncertainty_sweep_safety.png"
    ),
    dpi=300
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backup_uncertainty_sweep_safety.pdf"
    )
)

plt.close(fig)


# ============================================================
# 13. CORRELATION TABLE
# ============================================================

correlation_rows = []


for controller in CONTROLLERS:

    d = subset(
        "stress",
        controller
    )

    variables = [
        (
            "initial_distance",
            "steps"
        ),
        (
            "initial_distance",
            "final_error"
        ),
        (
            "path_length",
            "minimum_clearance"
        ),
        (
            "coarse_steps",
            "minimum_clearance"
        )
    ]


    for x_name, y_name in variables:

        x_values = (
            d[x_name]
            .to_numpy()
        )

        y_values = (
            d[y_name]
            .to_numpy()
        )


        # Skip correlation if a variable is constant.
        if (
            np.std(x_values) == 0
            or np.std(y_values) == 0
        ):

            r = np.nan
            p_value = np.nan

        else:

            r, p_value = (
                stats.pearsonr(
                    x_values,
                    y_values
                )
            )


        correlation_rows.append({
            "controller":
                LABELS[controller],

            "x":
                x_name,

            "y":
                y_name,

            "pearson_r":
                r,

            "p_value":
                p_value
        })


correlations = pd.DataFrame(
    correlation_rows
)


correlations.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "correlations.csv"
    ),
    index=False
)


# ============================================================
# 14. HUMAN-READABLE SUMMARY
# ============================================================

summary_file = os.path.join(
    OUTPUT_DIR,
    "presentation_numbers.txt"
)


with open(
    summary_file,
    "w"
) as f:

    f.write(
        "MEDICAL ROBOTICS PROJECT - PRESENTATION NUMBERS\n"
    )

    f.write(
        "=" * 60
        + "\n\n"
    )


    f.write(
        "FINAL CONFIRMATORY DATASET\n"
    )

    f.write(
        f"Total runs: {len(final_df)}\n"
    )

    f.write(
        "100 trials x 3 controllers x 2 regimes\n\n"
    )


    f.write(
        "STRESS REGIME\n"
    )

    f.write(
        "-" * 60
        + "\n"
    )


    for controller in CONTROLLERS:

        d = subset(
            "stress",
            controller
        )

        f.write(
            f"{LABELS[controller]}\n"
        )

        f.write(
            f"  Success: "
            f"{d['success'].mean()*100:.1f}%\n"
        )

        f.write(
            f"  Mean steps: "
            f"{d['steps'].mean():.3f}\n"
        )

        f.write(
            f"  Violations: "
            f"{int(d['violation'].sum())}/100\n"
        )

        f.write(
            f"  Mean clearance: "
            f"{d['minimum_clearance'].mean():.5f}\n"
        )

        f.write(
            f"  Mean final error: "
            f"{d['final_error'].mean():.5f}\n"
        )

        f.write(
            f"  Mean path length: "
            f"{d['path_length'].mean():.5f}\n"
        )

        f.write(
            f"  Fine steps: "
            f"{d['fine_steps'].mean():.3f}\n"
        )

        f.write(
            f"  Coarse steps: "
            f"{d['coarse_steps'].mean():.3f}\n\n"
        )


    f.write(
        "FAILURE TRIALS\n"
    )

    f.write(
        f"{failure_trials}\n\n"
    )


    f.write(
        "Exact McNemar p-value, "
        "Goal-Aware vs Risk-Aware safety: 0.0625\n"
    )


# ============================================================
# FINISH
# ============================================================

print("\nGenerated presentation-data files:")

for filename in sorted(
    os.listdir(
        OUTPUT_DIR
    )
):

    print(
        f"  {filename}"
    )


print("\n============================================================")
print(" PRESENTATION ANALYSIS COMPLETE")
print("============================================================\n")
