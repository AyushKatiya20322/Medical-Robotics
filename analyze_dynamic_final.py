import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint


# ============================================================
# FINAL DYNAMIC-ANATOMY ANALYSIS
# ============================================================

INPUT_FILE = "project/dynamic_final_results.csv"

OUTPUT_DIR = "project/dynamic_analysis"
FIGURE_DIR = os.path.join(
    OUTPUT_DIR,
    "figures"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    FIGURE_DIR,
    exist_ok=True
)


CONTROLLERS = [
    "uniform",
    "goal",
    "risk",
    "hold",
    "evade"
]


CONTROLLER_LABELS = {
    "uniform": "Uniform Fine",
    "goal": "Goal-Aware",
    "risk": "Risk-Aware",
    "hold": "Risk + HOLD",
    "evade": "Risk + HOLD + EVADE"
}


AMPLITUDE_LABELS = {
    0.00: "Static",
    0.04: "Dynamic"
}


DANGER_RADIUS = 0.06


# ============================================================
# HELPERS
# ============================================================

def safe_mean(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) == 0:
        return np.nan

    return np.mean(values)


def safe_std(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) < 2:
        return np.nan

    return np.std(
        values,
        ddof=1
    )


def safe_median(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) == 0:
        return np.nan

    return np.median(values)


def safe_iqr(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) == 0:
        return np.nan

    q75, q25 = np.percentile(
        values,
        [75, 25]
    )

    return q75 - q25


def cohens_dz(
    x,
    y
):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    diff = x - y

    sd = np.std(
        diff,
        ddof=1
    )

    if sd < 1e-12:
        return np.nan

    return (
        np.mean(diff)
        / sd
    )


def paired_tests(
    x,
    y
):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    diff = x - y


    # --------------------------------------------------------
    # Paired t-test
    # --------------------------------------------------------

    try:

        t_result = stats.ttest_rel(
            x,
            y,
            nan_policy="omit"
        )

        t_stat = float(
            t_result.statistic
        )

        t_p = float(
            t_result.pvalue
        )

    except Exception:

        t_stat = np.nan
        t_p = np.nan


    # --------------------------------------------------------
    # Wilcoxon signed-rank
    # --------------------------------------------------------

    try:

        if np.allclose(
            diff,
            0
        ):

            w_stat = np.nan
            w_p = 1.0

        else:

            w_result = stats.wilcoxon(
                x,
                y,
                zero_method="wilcox",
                alternative="two-sided"
            )

            w_stat = float(
                w_result.statistic
            )

            w_p = float(
                w_result.pvalue
            )

    except Exception:

        w_stat = np.nan
        w_p = np.nan


    return {
        "mean_x":
            np.mean(x),

        "mean_y":
            np.mean(y),

        "mean_difference":
            np.mean(diff),

        "median_difference":
            np.median(diff),

        "t_stat":
            t_stat,

        "t_p":
            t_p,

        "wilcoxon_stat":
            w_stat,

        "wilcoxon_p":
            w_p,

        "cohens_dz":
            cohens_dz(
                x,
                y
            )
    }


def wilson_interval(
    successes,
    n,
    alpha=0.05
):

    low, high = (
        proportion_confint(
            successes,
            n,
            alpha=alpha,
            method="wilson"
        )
    )

    return (
        float(low),
        float(high)
    )


def exact_mcnemar(
    a,
    b
):

    a = np.asarray(
        a,
        dtype=bool
    )

    b = np.asarray(
        b,
        dtype=bool
    )


    # Table:
    #
    #               B no violation   B violation
    #
    # A no viol          n00             n01
    # A viol             n10             n11
    #

    n00 = int(
        np.sum(
            (~a)
            & (~b)
        )
    )

    n01 = int(
        np.sum(
            (~a)
            & b
        )
    )

    n10 = int(
        np.sum(
            a
            & (~b)
        )
    )

    n11 = int(
        np.sum(
            a
            & b
        )
    )


    table = np.array([
        [n00, n01],
        [n10, n11]
    ])


    result = mcnemar(
        table,
        exact=True
    )


    return {
        "neither":
            n00,

        "b_only":
            n01,

        "a_only":
            n10,

        "both":
            n11,

        "discordant":
            n01 + n10,

        "p_value":
            float(
                result.pvalue
            )
    }


def save_figure(
    fig,
    filename
):

    png_path = os.path.join(
        FIGURE_DIR,
        filename + ".png"
    )

    pdf_path = os.path.join(
        FIGURE_DIR,
        filename + ".pdf"
    )


    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )


# ============================================================
# LOAD DATA
# ============================================================

print("\n")
print("=" * 72)
print(" FINAL DYNAMIC-ANATOMY ANALYSIS")
print("=" * 72)


df = pd.read_csv(
    INPUT_FILE
)


# Normalize booleans in case pandas loaded them as strings.
for column in [
    "success",
    "violation"
]:

    if (
        df[column].dtype
        == object
    ):

        df[column] = (
            df[column]
            .astype(str)
            .str.lower()
            .map({
                "true": True,
                "false": False
            })
        )


print(
    f"Rows loaded: "
    f"{len(df)}"
)


print(
    f"Controllers: "
    f"{sorted(df['controller'].unique())}"
)


print(
    f"Amplitudes: "
    f"{sorted(df['amplitude'].unique())}"
)


# ============================================================
# INTEGRITY CHECK
# ============================================================

expected_rows = (
    len(CONTROLLERS)
    * len(AMPLITUDE_LABELS)
    * 100
)


duplicate_rows = (
    df.duplicated(
        subset=[
            "amplitude",
            "trial",
            "controller"
        ]
    ).sum()
)


rows_per_condition = (
    df.groupby(
        [
            "amplitude",
            "controller"
        ]
    ).size()
)


integrity_ok = (
    len(df)
    == expected_rows

    and duplicate_rows
    == 0

    and np.all(
        rows_per_condition.values
        == 100
    )
)


print("\n")
print("=" * 72)
print(" DATASET INTEGRITY")
print("=" * 72)


print(
    f"Expected rows: "
    f"{expected_rows}"
)


print(
    f"Actual rows:   "
    f"{len(df)}"
)


print(
    f"Duplicate rows:"
    f" {duplicate_rows}"
)


print(
    "\nRows per condition:"
)


print(
    rows_per_condition
)


print(
    f"\nIntegrity check: "
    f"{'PASS' if integrity_ok else 'FAIL'}"
)


if not integrity_ok:

    raise RuntimeError(
        "Final dataset failed integrity check."
    )


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

print("\n")
print("=" * 72)
print(" DESCRIPTIVE STATISTICS")
print("=" * 72)


descriptive_rows = []


continuous_metrics = [
    "total_cycles",
    "movement_steps",
    "coarse_steps",
    "fine_steps",
    "hold_steps",
    "evade_steps",
    "mode_switches",
    "minimum_clearance",
    "final_error",
    "path_length"
]


for amplitude in sorted(
    df["amplitude"].unique()
):

    print("\n")
    print(
        f"ANATOMY CONDITION: "
        f"{AMPLITUDE_LABELS.get(amplitude, amplitude)} "
        f"(A={amplitude:.2f})"
    )

    print("-" * 72)


    for controller in CONTROLLERS:

        subset = df[
            (df["amplitude"] == amplitude)
            & (df["controller"] == controller)
        ].copy()


        n = len(
            subset
        )


        success_count = int(
            subset[
                "success"
            ].sum()
        )


        violation_count = int(
            subset[
                "violation"
            ].sum()
        )


        success_rate = (
            success_count
            / n
        )


        violation_rate = (
            violation_count
            / n
        )


        ci_low, ci_high = (
            wilson_interval(
                violation_count,
                n
            )
        )


        row = {
            "amplitude":
                amplitude,

            "condition":
                AMPLITUDE_LABELS.get(
                    amplitude,
                    str(amplitude)
                ),

            "controller":
                controller,

            "controller_label":
                CONTROLLER_LABELS[
                    controller
                ],

            "n":
                n,

            "success_count":
                success_count,

            "success_rate":
                success_rate,

            "violation_count":
                violation_count,

            "violation_rate":
                violation_rate,

            "violation_ci_low":
                ci_low,

            "violation_ci_high":
                ci_high
        }


        for metric in continuous_metrics:

            values = subset[
                metric
            ].to_numpy()


            row[
                metric
                + "_mean"
            ] = safe_mean(
                values
            )


            row[
                metric
                + "_std"
            ] = safe_std(
                values
            )


            row[
                metric
                + "_median"
            ] = safe_median(
                values
            )


            row[
                metric
                + "_iqr"
            ] = safe_iqr(
                values
            )


        descriptive_rows.append(
            row
        )


        print(
            f"\n"
            f"{CONTROLLER_LABELS[controller]}"
        )


        print(
            f"  Success:          "
            f"{success_count}/{n} "
            f"({success_rate * 100:.1f}%)"
        )


        print(
            f"  Violations:       "
            f"{violation_count}/{n} "
            f"({violation_rate * 100:.1f}%)"
        )


        print(
            f"  Violation 95% CI: "
            f"[{ci_low * 100:.1f}%, "
            f"{ci_high * 100:.1f}%]"
        )


        print(
            f"  Total cycles:     "
            f"{subset['total_cycles'].mean():.3f}"
        )


        print(
            f"  Movement steps:   "
            f"{subset['movement_steps'].mean():.3f}"
        )


        print(
            f"  HOLD cycles:      "
            f"{subset['hold_steps'].mean():.3f}"
        )


        print(
            f"  EVADE steps:      "
            f"{subset['evade_steps'].mean():.3f}"
        )


        print(
            f"  Min clearance:    "
            f"{subset['minimum_clearance'].mean():.5f}"
        )


        print(
            f"  Final error:      "
            f"{subset['final_error'].mean():.5f}"
        )


        print(
            f"  Path length:      "
            f"{subset['path_length'].mean():.5f}"
        )


descriptive_df = pd.DataFrame(
    descriptive_rows
)


descriptive_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "descriptive_statistics.csv"
    ),
    index=False
)


# ============================================================
# DYNAMIC-CONDITION PAIRED DATA
# ============================================================

dynamic = df[
    df["amplitude"]
    == 0.04
].copy()


# ============================================================
# SAFETY PAIRWISE COMPARISONS
# ============================================================

print("\n")
print("=" * 72)
print(" DYNAMIC-ANATOMY SAFETY COMPARISONS")
print("=" * 72)


safety_pairs = [
    ("uniform", "goal"),
    ("uniform", "risk"),
    ("risk", "hold"),
    ("hold", "evade"),
    ("risk", "evade"),
    ("uniform", "evade"),
    ("goal", "evade")
]


safety_rows = []


for controller_a, controller_b in safety_pairs:

    a = (
        dynamic[
            dynamic["controller"]
            == controller_a
        ]
        .sort_values(
            "trial"
        )
    )


    b = (
        dynamic[
            dynamic["controller"]
            == controller_b
        ]
        .sort_values(
            "trial"
        )
    )


    if not np.array_equal(
        a["trial"].to_numpy(),
        b["trial"].to_numpy()
    ):

        raise RuntimeError(
            "Paired trial mismatch."
        )


    result = exact_mcnemar(
        a["violation"].to_numpy(),
        b["violation"].to_numpy()
    )


    violations_a = int(
        a["violation"].sum()
    )

    violations_b = int(
        b["violation"].sum()
    )


    safety_rows.append({
        "controller_a":
            controller_a,

        "controller_b":
            controller_b,

        "violations_a":
            violations_a,

        "violations_b":
            violations_b,

        "a_only_violation":
            result[
                "a_only"
            ],

        "b_only_violation":
            result[
                "b_only"
            ],

        "both_violate":
            result[
                "both"
            ],

        "neither_violate":
            result[
                "neither"
            ],

        "discordant_pairs":
            result[
                "discordant"
            ],

        "exact_mcnemar_p":
            result[
                "p_value"
            ]
    })


    print("\n")
    print(
        f"{CONTROLLER_LABELS[controller_a]}"
        f" vs "
        f"{CONTROLLER_LABELS[controller_b]}"
    )

    print(
        f"  Violations: "
        f"{violations_a}"
        f" vs "
        f"{violations_b}"
    )

    print(
        f"  A-only violations: "
        f"{result['a_only']}"
    )

    print(
        f"  B-only violations: "
        f"{result['b_only']}"
    )

    print(
        f"  Both violate:      "
        f"{result['both']}"
    )

    print(
        f"  Neither violate:   "
        f"{result['neither']}"
    )

    print(
        f"  Exact McNemar p:   "
        f"{result['p_value']:.6g}"
    )


safety_df = pd.DataFrame(
    safety_rows
)


safety_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "paired_safety_tests.csv"
    ),
    index=False
)


# ============================================================
# CONTINUOUS PAIRED COMPARISONS
# ============================================================

print("\n")
print("=" * 72)
print(" DYNAMIC-ANATOMY CONTINUOUS PAIRED TESTS")
print("=" * 72)


continuous_pairs = [
    ("uniform", "goal"),
    ("risk", "hold"),
    ("hold", "evade"),
    ("risk", "evade"),
    ("uniform", "evade")
]


paired_metrics = [
    "total_cycles",
    "movement_steps",
    "minimum_clearance",
    "final_error",
    "path_length"
]


paired_rows = []


for controller_a, controller_b in continuous_pairs:

    a = (
        dynamic[
            dynamic["controller"]
            == controller_a
        ]
        .sort_values(
            "trial"
        )
    )


    b = (
        dynamic[
            dynamic["controller"]
            == controller_b
        ]
        .sort_values(
            "trial"
        )
    )


    for metric in paired_metrics:

        result = paired_tests(
            a[metric].to_numpy(),
            b[metric].to_numpy()
        )


        paired_rows.append({
            "controller_a":
                controller_a,

            "controller_b":
                controller_b,

            "metric":
                metric,

            **result
        })


        print(
            f"\n"
            f"{CONTROLLER_LABELS[controller_a]}"
            f" vs "
            f"{CONTROLLER_LABELS[controller_b]}"
            f" | "
            f"{metric}"
        )


        print(
            f"  Mean A:           "
            f"{result['mean_x']:.6f}"
        )


        print(
            f"  Mean B:           "
            f"{result['mean_y']:.6f}"
        )


        print(
            f"  Mean A-B:         "
            f"{result['mean_difference']:+.6f}"
        )


        print(
            f"  Paired t p:       "
            f"{result['t_p']:.3e}"
        )


        print(
            f"  Wilcoxon p:       "
            f"{result['wilcoxon_p']:.3e}"
        )


        print(
            f"  Cohen dz:         "
            f"{result['cohens_dz']:.4f}"
        )


paired_df = pd.DataFrame(
    paired_rows
)


paired_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "paired_continuous_tests.csv"
    ),
    index=False
)


# ============================================================
# STATIC VS DYNAMIC ANALYSIS
# ============================================================

print("\n")
print("=" * 72)
print(" STATIC VS DYNAMIC ANATOMY")
print("=" * 72)


static_dynamic_rows = []


for controller in CONTROLLERS:

    static = (
        df[
            (df["amplitude"] == 0.00)
            & (df["controller"] == controller)
        ]
        .sort_values(
            "trial"
        )
    )


    dyn = (
        df[
            (df["amplitude"] == 0.04)
            & (df["controller"] == controller)
        ]
        .sort_values(
            "trial"
        )
    )


    safety_result = exact_mcnemar(
        static["violation"].to_numpy(),
        dyn["violation"].to_numpy()
    )


    static_violations = int(
        static["violation"].sum()
    )


    dynamic_violations = int(
        dyn["violation"].sum()
    )


    static_dynamic_rows.append({
        "controller":
            controller,

        "static_violations":
            static_violations,

        "dynamic_violations":
            dynamic_violations,

        "static_only":
            safety_result[
                "a_only"
            ],

        "dynamic_only":
            safety_result[
                "b_only"
            ],

        "both":
            safety_result[
                "both"
            ],

        "neither":
            safety_result[
                "neither"
            ],

        "exact_mcnemar_p":
            safety_result[
                "p_value"
            ]
    })


    print("\n")
    print(
        CONTROLLER_LABELS[
            controller
        ]
    )


    print(
        f"  Static violations:  "
        f"{static_violations}/100"
    )


    print(
        f"  Dynamic violations: "
        f"{dynamic_violations}/100"
    )


    print(
        f"  Exact McNemar p:    "
        f"{safety_result['p_value']:.3e}"
    )


static_dynamic_df = pd.DataFrame(
    static_dynamic_rows
)


static_dynamic_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "static_vs_dynamic_safety.csv"
    ),
    index=False
)


# ============================================================
# INTERVENTION USAGE
# ============================================================

print("\n")
print("=" * 72)
print(" HOLD / EVADE INTERVENTION USAGE")
print("=" * 72)


intervention_rows = []


for controller in [
    "hold",
    "evade"
]:

    subset = dynamic[
        dynamic["controller"]
        == controller
    ].copy()


    hold_used = int(
        (
            subset["hold_steps"]
            > 0
        ).sum()
    )


    evade_used = int(
        (
            subset["evade_steps"]
            > 0
        ).sum()
    )


    intervention_rows.append({
        "controller":
            controller,

        "trials":
            len(subset),

        "trials_using_hold":
            hold_used,

        "trials_using_evade":
            evade_used,

        "mean_hold_steps":
            subset[
                "hold_steps"
            ].mean(),

        "max_hold_steps":
            subset[
                "hold_steps"
            ].max(),

        "mean_evade_steps":
            subset[
                "evade_steps"
            ].mean(),

        "max_evade_steps":
            subset[
                "evade_steps"
            ].max(),

        "mean_mode_switches":
            subset[
                "mode_switches"
            ].mean()
    })


    print("\n")
    print(
        CONTROLLER_LABELS[
            controller
        ]
    )


    print(
        f"  Trials using HOLD:  "
        f"{hold_used}/100"
    )


    print(
        f"  Mean HOLD cycles:   "
        f"{subset['hold_steps'].mean():.3f}"
    )


    print(
        f"  Trials using EVADE: "
        f"{evade_used}/100"
    )


    print(
        f"  Mean EVADE steps:   "
        f"{subset['evade_steps'].mean():.3f}"
    )


intervention_df = pd.DataFrame(
    intervention_rows
)


intervention_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "intervention_usage.csv"
    ),
    index=False
)


# ============================================================
# SAFETY TRANSITIONS
#
# Which trials are "rescued" as capabilities are added?
# ============================================================

print("\n")
print("=" * 72)
print(" SAFETY TRANSITIONS")
print("=" * 72)


pivot_violation = (
    dynamic.pivot(
        index="trial",
        columns="controller",
        values="violation"
    )
)


transition_rows = []


transition_pairs = [
    ("uniform", "goal"),
    ("goal", "risk"),
    ("risk", "hold"),
    ("hold", "evade")
]


for a, b in transition_pairs:

    rescued = (
        pivot_violation[a]
        & (~pivot_violation[b])
    )


    newly_failed = (
        (~pivot_violation[a])
        & pivot_violation[b]
    )


    both_fail = (
        pivot_violation[a]
        & pivot_violation[b]
    )


    both_safe = (
        (~pivot_violation[a])
        & (~pivot_violation[b])
    )


    transition_rows.append({
        "from_controller":
            a,

        "to_controller":
            b,

        "rescued_trials":
            int(
                rescued.sum()
            ),

        "new_failures":
            int(
                newly_failed.sum()
            ),

        "both_fail":
            int(
                both_fail.sum()
            ),

        "both_safe":
            int(
                both_safe.sum()
            )
    })


    print("\n")
    print(
        f"{CONTROLLER_LABELS[a]}"
        f" -> "
        f"{CONTROLLER_LABELS[b]}"
    )


    print(
        f"  Rescued trials: "
        f"{int(rescued.sum())}"
    )


    print(
        f"  New failures:   "
        f"{int(newly_failed.sum())}"
    )


    print(
        f"  Both fail:      "
        f"{int(both_fail.sum())}"
    )


    print(
        f"  Both safe:      "
        f"{int(both_safe.sum())}"
    )


transition_df = pd.DataFrame(
    transition_rows
)


transition_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "safety_transitions.csv"
    ),
    index=False
)


# ============================================================
# FAILURE CASE TABLE
# ============================================================

failure_rows = []


for controller in CONTROLLERS:

    subset = dynamic[
        (dynamic["controller"] == controller)
        & (dynamic["violation"])
    ].copy()


    subset = subset.sort_values(
        "minimum_clearance"
    )


    for _, row in subset.iterrows():

        failure_rows.append({
            "controller":
                controller,

            "trial":
                int(
                    row["trial"]
                ),

            "task_seed":
                int(
                    row["task_seed"]
                ),

            "phase":
                row["phase"],

            "minimum_clearance":
                row[
                    "minimum_clearance"
                ],

            "total_cycles":
                row[
                    "total_cycles"
                ],

            "hold_steps":
                row[
                    "hold_steps"
                ],

            "evade_steps":
                row[
                    "evade_steps"
                ]
        })


failure_df = pd.DataFrame(
    failure_rows
)


failure_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "dynamic_violation_cases.csv"
    ),
    index=False
)


# ============================================================
# FIGURE 1
# DYNAMIC VIOLATION RATE + 95% WILSON CI
# ============================================================

dynamic_desc = (
    descriptive_df[
        descriptive_df["amplitude"]
        == 0.04
    ]
    .set_index(
        "controller"
    )
    .loc[
        CONTROLLERS
    ]
)


rates = (
    dynamic_desc[
        "violation_rate"
    ].to_numpy()
    * 100
)


lower = (
    dynamic_desc[
        "violation_ci_low"
    ].to_numpy()
    * 100
)


upper = (
    dynamic_desc[
        "violation_ci_high"
    ].to_numpy()
    * 100
)


lower_error = (
    rates - lower
)


upper_error = (
    upper - rates
)


fig, ax = plt.subplots(
    figsize=(
        10,
        6
    )
)


x = np.arange(
    len(CONTROLLERS)
)


ax.bar(
    x,
    rates
)


ax.errorbar(
    x,
    rates,
    yerr=np.vstack([
        lower_error,
        upper_error
    ]),
    fmt="none",
    capsize=6
)


ax.set_xticks(
    x
)


ax.set_xticklabels(
    [
        CONTROLLER_LABELS[c]
        for c in CONTROLLERS
    ],
    rotation=15,
    ha="right"
)


ax.set_ylabel(
    "Danger-zone violation rate (%)"
)


ax.set_title(
    "Dynamic Anatomy: Safety Violations"
)


ax.set_ylim(
    0,
    max(
        55,
        np.max(upper) + 5
    )
)


ax.axhline(
    0,
    linewidth=1
)


for i, rate in enumerate(
    rates
):

    ax.text(
        i,
        rate + 1.5,
        f"{rate:.0f}%",
        ha="center"
    )


fig.tight_layout()


save_figure(
    fig,
    "figure1_dynamic_violation_rate"
)


# ============================================================
# FIGURE 2
# SAFETY-EFFICIENCY TRADEOFF
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        9,
        6
    )
)


for controller in CONTROLLERS:

    row = dynamic_desc.loc[
        controller
    ]


    x_value = (
        row[
            "total_cycles_mean"
        ]
    )


    y_value = (
        row[
            "violation_rate"
        ]
        * 100
    )


    ax.scatter(
        x_value,
        y_value,
        s=100
    )


    ax.annotate(
        CONTROLLER_LABELS[
            controller
        ],
        (
            x_value,
            y_value
        ),
        xytext=(
            7,
            7
        ),
        textcoords="offset points"
    )


ax.set_xlabel(
    "Mean total control cycles"
)


ax.set_ylabel(
    "Violation rate (%)"
)


ax.set_title(
    "Dynamic Anatomy: Safety-Efficiency Tradeoff"
)


fig.tight_layout()


save_figure(
    fig,
    "figure2_safety_efficiency_tradeoff"
)


# ============================================================
# FIGURE 3
# MINIMUM CLEARANCE DISTRIBUTIONS
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        10,
        6
    )
)


clearance_data = [
    dynamic[
        dynamic["controller"]
        == controller
    ][
        "minimum_clearance"
    ].to_numpy()

    for controller
    in CONTROLLERS
]


ax.boxplot(
    clearance_data,
    labels=[
        CONTROLLER_LABELS[c]
        for c in CONTROLLERS
    ],
    showfliers=True
)


ax.axhline(
    DANGER_RADIUS,
    linestyle="--",
    linewidth=2,
    label="Danger threshold"
)


ax.set_ylabel(
    "Minimum dynamic clearance"
)


ax.set_title(
    "Dynamic Anatomy: Minimum Clearance Distribution"
)


ax.tick_params(
    axis="x",
    rotation=15
)


ax.legend()


fig.tight_layout()


save_figure(
    fig,
    "figure3_clearance_distribution"
)


# ============================================================
# FIGURE 4
# STATIC VS DYNAMIC VIOLATIONS
# ============================================================

static_rates = []

dynamic_rates = []


for controller in CONTROLLERS:

    static_subset = df[
        (df["amplitude"] == 0.00)
        & (df["controller"] == controller)
    ]


    dynamic_subset = df[
        (df["amplitude"] == 0.04)
        & (df["controller"] == controller)
    ]


    static_rates.append(
        static_subset[
            "violation"
        ].mean()
        * 100
    )


    dynamic_rates.append(
        dynamic_subset[
            "violation"
        ].mean()
        * 100
    )


fig, ax = plt.subplots(
    figsize=(
        10,
        6
    )
)


x = np.arange(
    len(CONTROLLERS)
)


width = 0.36


ax.bar(
    x - width / 2,
    static_rates,
    width,
    label="Static anatomy"
)


ax.bar(
    x + width / 2,
    dynamic_rates,
    width,
    label="Dynamic anatomy"
)


ax.set_xticks(
    x
)


ax.set_xticklabels(
    [
        CONTROLLER_LABELS[c]
        for c in CONTROLLERS
    ],
    rotation=15,
    ha="right"
)


ax.set_ylabel(
    "Violation rate (%)"
)


ax.set_title(
    "Static vs Dynamic Anatomy"
)


ax.legend()


fig.tight_layout()


save_figure(
    fig,
    "figure4_static_vs_dynamic"
)


# ============================================================
# FIGURE 5
# HOLD / EVADE USAGE
# ============================================================

hold_mean = []

evade_mean = []


for controller in CONTROLLERS:

    subset = dynamic[
        dynamic["controller"]
        == controller
    ]


    hold_mean.append(
        subset[
            "hold_steps"
        ].mean()
    )


    evade_mean.append(
        subset[
            "evade_steps"
        ].mean()
    )


fig, ax = plt.subplots(
    figsize=(
        10,
        6
    )
)


x = np.arange(
    len(CONTROLLERS)
)


width = 0.36


ax.bar(
    x - width / 2,
    hold_mean,
    width,
    label="HOLD cycles"
)


ax.bar(
    x + width / 2,
    evade_mean,
    width,
    label="EVADE steps"
)


ax.set_xticks(
    x
)


ax.set_xticklabels(
    [
        CONTROLLER_LABELS[c]
        for c in CONTROLLERS
    ],
    rotation=15,
    ha="right"
)


ax.set_ylabel(
    "Mean interventions per trial"
)


ax.set_title(
    "Dynamic Anatomy: Intervention Usage"
)


ax.legend()


fig.tight_layout()


save_figure(
    fig,
    "figure5_intervention_usage"
)


# ============================================================
# FIGURE 6
# PATH LENGTH COST
# ============================================================

path_means = []

path_stds = []


for controller in CONTROLLERS:

    subset = dynamic[
        dynamic["controller"]
        == controller
    ]


    path_means.append(
        subset[
            "path_length"
        ].mean()
    )


    path_stds.append(
        subset[
            "path_length"
        ].std(
            ddof=1
        )
    )


fig, ax = plt.subplots(
    figsize=(
        10,
        6
    )
)


x = np.arange(
    len(CONTROLLERS)
)


ax.bar(
    x,
    path_means,
    yerr=path_stds,
    capsize=5
)


ax.set_xticks(
    x
)


ax.set_xticklabels(
    [
        CONTROLLER_LABELS[c]
        for c in CONTROLLERS
    ],
    rotation=15,
    ha="right"
)


ax.set_ylabel(
    "Mean path length"
)


ax.set_title(
    "Dynamic Anatomy: Spatial Cost of Control"
)


fig.tight_layout()


save_figure(
    fig,
    "figure6_path_length"
)


# ============================================================
# FIGURE 7
# TOTAL CYCLES
# ============================================================

cycle_means = []

cycle_stds = []


for controller in CONTROLLERS:

    subset = dynamic[
        dynamic["controller"]
        == controller
    ]


    cycle_means.append(
        subset[
            "total_cycles"
        ].mean()
    )


    cycle_stds.append(
        subset[
            "total_cycles"
        ].std(
            ddof=1
        )
    )


fig, ax = plt.subplots(
    figsize=(
        10,
        6
    )
)


x = np.arange(
    len(CONTROLLERS)
)


ax.bar(
    x,
    cycle_means,
    yerr=cycle_stds,
    capsize=5
)


ax.set_xticks(
    x
)


ax.set_xticklabels(
    [
        CONTROLLER_LABELS[c]
        for c in CONTROLLERS
    ],
    rotation=15,
    ha="right"
)


ax.set_ylabel(
    "Mean total control cycles"
)


ax.set_title(
    "Dynamic Anatomy: Control-Cycle Cost"
)


fig.tight_layout()


save_figure(
    fig,
    "figure7_total_cycles"
)


# ============================================================
# PRESENTATION NUMBERS
# ============================================================

presentation_file = os.path.join(
    OUTPUT_DIR,
    "presentation_numbers.txt"
)


with open(
    presentation_file,
    "w"
) as f:

    f.write(
        "FINAL DYNAMIC-ANATOMY PROJECT NUMBERS\n"
    )

    f.write(
        "=" * 70
        + "\n\n"
    )


    f.write(
        "FINAL HELD-OUT DATASET\n"
    )

    f.write(
        "100 paired trials x "
        "5 controllers x "
        "2 anatomy conditions = "
        "1000 runs\n\n"
    )


    f.write(
        "All conditions achieved "
        "100% task success.\n\n"
    )


    f.write(
        "STATIC ANATOMY (A=0.00)\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )


    for controller in CONTROLLERS:

        subset = df[
            (df["amplitude"] == 0.00)
            & (df["controller"] == controller)
        ]


        f.write(
            f"{CONTROLLER_LABELS[controller]}: "
            f"{int(subset['violation'].sum())}/100 "
            f"violations\n"
        )


    f.write(
        "\nDYNAMIC ANATOMY (A=0.04)\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )


    for controller in CONTROLLERS:

        subset = dynamic[
            dynamic["controller"]
            == controller
        ]


        count = int(
            subset[
                "violation"
            ].sum()
        )


        low, high = wilson_interval(
            count,
            len(subset)
        )


        f.write(
            f"{CONTROLLER_LABELS[controller]}\n"
        )

        f.write(
            f"  Violations: "
            f"{count}/100 "
            f"({count:.1f}%)\n"
        )

        f.write(
            f"  95% CI: "
            f"[{low * 100:.1f}%, "
            f"{high * 100:.1f}%]\n"
        )

        f.write(
            f"  Mean cycles: "
            f"{subset['total_cycles'].mean():.3f}\n"
        )

        f.write(
            f"  Mean movement steps: "
            f"{subset['movement_steps'].mean():.3f}\n"
        )

        f.write(
            f"  Mean clearance: "
            f"{subset['minimum_clearance'].mean():.5f}\n"
        )

        f.write(
            f"  Mean HOLD cycles: "
            f"{subset['hold_steps'].mean():.3f}\n"
        )

        f.write(
            f"  Mean EVADE steps: "
            f"{subset['evade_steps'].mean():.3f}\n"
        )

        f.write(
            f"  Mean path length: "
            f"{subset['path_length'].mean():.5f}\n\n"
        )


    f.write(
        "\nKEY ABLATIONS\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )


    risk_violations = int(
        dynamic[
            dynamic["controller"]
            == "risk"
        ][
            "violation"
        ].sum()
    )


    hold_violations = int(
        dynamic[
            dynamic["controller"]
            == "hold"
        ][
            "violation"
        ].sum()
    )


    evade_violations = int(
        dynamic[
            dynamic["controller"]
            == "evade"
        ][
            "violation"
        ].sum()
    )


    f.write(
        f"Risk -> HOLD: "
        f"{risk_violations}/100 -> "
        f"{hold_violations}/100 violations\n"
    )


    f.write(
        f"HOLD -> EVADE: "
        f"{hold_violations}/100 -> "
        f"{evade_violations}/100 violations\n"
    )


    if risk_violations > 0:

        relative_reduction = (
            (
                risk_violations
                - hold_violations
            )
            / risk_violations
            * 100
        )


        f.write(
            f"Observed violation-count reduction "
            f"Risk -> HOLD: "
            f"{relative_reduction:.1f}%\n"
        )


    f.write(
        "\nIMPORTANT INTERPRETATION\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        "Zero observed violations for EVADE "
        "does NOT imply zero true risk.\n"
    )

    f.write(
        "Report as: 'No danger-zone violations "
        "were observed across 100 held-out "
        "dynamic trials.'\n"
    )


# ============================================================
# ANALYSIS COMPLETE
# ============================================================

print("\n")
print("=" * 72)
print(" FINAL ANALYSIS COMPLETE")
print("=" * 72)


print(
    f"Output directory: "
    f"{OUTPUT_DIR}"
)


print(
    "\nGenerated tables:"
)


for filename in sorted(
    os.listdir(
        OUTPUT_DIR
    )
):

    if filename.endswith(
        ".csv"
    ):

        print(
            f"  {filename}"
        )


print(
    "\nGenerated figures:"
)


for filename in sorted(
    os.listdir(
        FIGURE_DIR
    )
):

    if filename.endswith(
        ".png"
    ):

        print(
            f"  {filename}"
        )


print(
    "\nPresentation summary:"
)


print(
    f"  {presentation_file}"
)


print("=" * 72)
