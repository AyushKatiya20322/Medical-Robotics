import pandas as pd
import numpy as np
from scipy import stats


# ============================================================
# LOAD FINAL DATA
# ============================================================

FILE = "project/final_results.csv"

df = pd.read_csv(FILE)

print("\n====================================================")
print(" FINAL CONFIRMATORY ANALYSIS")
print("====================================================")

print(f"Rows loaded:          {len(df)}")
print(f"Regimes:              {df['regime'].unique()}")
print(f"Controllers:          {df['controller'].unique()}")
print(f"Unique task seeds:    {df['task_seed'].nunique()}")


# ============================================================
# HELPER
# ============================================================

def get_controller_data(regime, controller):

    return (
        df[
            (df["regime"] == regime)
            & (df["controller"] == controller)
        ]
        .sort_values("trial")
        .reset_index(drop=True)
    )


def summarize(regime, controller):

    d = get_controller_data(
        regime,
        controller
    )

    return {
        "success":
            d["success"].mean() * 100,

        "steps":
            d["steps"].mean(),

        "clearance":
            d["minimum_clearance"].mean(),

        "violations":
            d["violation"].sum(),

        "violation_rate":
            d["violation"].mean() * 100,

        "error":
            d["final_error"].mean(),

        "path":
            d["path_length"].mean(),

        "fine":
            d["fine_steps"].mean(),

        "coarse":
            d["coarse_steps"].mean()
    }


# ============================================================
# SUMMARY TABLES
# ============================================================

for regime in [
    "equal",
    "stress"
]:

    print("\n")
    print("=" * 52)
    print(
        f" REGIME: {regime.upper()}"
    )
    print("=" * 52)

    for controller in [
        "uniform",
        "goal",
        "risk"
    ]:

        s = summarize(
            regime,
            controller
        )

        print(
            f"\n{controller.upper()}"
        )

        print(
            f"Success rate:       "
            f"{s['success']:.1f}%"
        )

        print(
            f"Average steps:      "
            f"{s['steps']:.3f}"
        )

        print(
            f"Mean clearance:     "
            f"{s['clearance']:.5f}"
        )

        print(
            f"Violations:         "
            f"{s['violations']} / 100"
        )

        print(
            f"Violation rate:     "
            f"{s['violation_rate']:.1f}%"
        )

        print(
            f"Final error:        "
            f"{s['error']:.5f}"
        )

        print(
            f"Path length:        "
            f"{s['path']:.5f}"
        )

        print(
            f"Fine steps:         "
            f"{s['fine']:.3f}"
        )

        print(
            f"Coarse steps:       "
            f"{s['coarse']:.3f}"
        )


# ============================================================
# EFFICIENCY COMPARISONS
# ============================================================

print("\n")
print("====================================================")
print(" EFFICIENCY COMPARISONS")
print("====================================================")


for regime in [
    "equal",
    "stress"
]:

    uniform = get_controller_data(
        regime,
        "uniform"
    )

    goal = get_controller_data(
        regime,
        "goal"
    )

    risk = get_controller_data(
        regime,
        "risk"
    )


    uniform_steps = (
        uniform["steps"].to_numpy()
    )

    goal_steps = (
        goal["steps"].to_numpy()
    )

    risk_steps = (
        risk["steps"].to_numpy()
    )


    goal_reduction = (
        (
            uniform_steps.mean()
            - goal_steps.mean()
        )
        / uniform_steps.mean()
        * 100
    )


    risk_reduction = (
        (
            uniform_steps.mean()
            - risk_steps.mean()
        )
        / uniform_steps.mean()
        * 100
    )


    print(
        f"\n{regime.upper()}"
    )

    print(
        f"Goal-aware step reduction "
        f"vs uniform:     "
        f"{goal_reduction:.2f}%"
    )

    print(
        f"Risk-aware step reduction "
        f"vs uniform:     "
        f"{risk_reduction:.2f}%"
    )


    # --------------------------------------------------------
    # PAIRED TESTS
    # --------------------------------------------------------

    goal_test = stats.ttest_rel(
        uniform_steps,
        goal_steps
    )

    risk_test = stats.ttest_rel(
        uniform_steps,
        risk_steps
    )


    print(
        f"Goal vs uniform "
        f"paired t-test p: "
        f"{goal_test.pvalue:.3e}"
    )

    print(
        f"Risk vs uniform "
        f"paired t-test p: "
        f"{risk_test.pvalue:.3e}"
    )


# ============================================================
# STRESS-REGIME SAFETY
# ============================================================

print("\n")
print("====================================================")
print(" STRESS-REGIME SAFETY ANALYSIS")
print("====================================================")


uniform = get_controller_data(
    "stress",
    "uniform"
)

goal = get_controller_data(
    "stress",
    "goal"
)

risk = get_controller_data(
    "stress",
    "risk"
)


uniform_v = (
    uniform["violation"]
    .astype(int)
    .to_numpy()
)

goal_v = (
    goal["violation"]
    .astype(int)
    .to_numpy()
)

risk_v = (
    risk["violation"]
    .astype(int)
    .to_numpy()
)


print(
    f"Uniform violations:    "
    f"{uniform_v.sum()} / 100"
)

print(
    f"Goal-aware violations: "
    f"{goal_v.sum()} / 100"
)

print(
    f"Risk-aware violations: "
    f"{risk_v.sum()} / 100"
)


# ============================================================
# EXACT PAIRED SAFETY COMPARISON
# ============================================================

# McNemar exact test can be implemented as an exact
# binomial test on discordant paired outcomes.
#
# Compare goal-aware vs risk-aware.

goal_only = np.sum(
    (goal_v == 1)
    & (risk_v == 0)
)

risk_only = np.sum(
    (goal_v == 0)
    & (risk_v == 1)
)

both_violate = np.sum(
    (goal_v == 1)
    & (risk_v == 1)
)

neither = np.sum(
    (goal_v == 0)
    & (risk_v == 0)
)


print("\nGOAL vs RISK paired safety table")
print("----------------------------------------")

print(
    f"Goal violation only:   "
    f"{goal_only}"
)

print(
    f"Risk violation only:   "
    f"{risk_only}"
)

print(
    f"Both violate:          "
    f"{both_violate}"
)

print(
    f"Neither violates:      "
    f"{neither}"
)


discordant = (
    goal_only
    + risk_only
)


if discordant > 0:

    mcnemar_exact = stats.binomtest(
        min(
            goal_only,
            risk_only
        ),
        n=discordant,
        p=0.5,
        alternative="two-sided"
    )

    print(
        f"Exact McNemar p:       "
        f"{mcnemar_exact.pvalue:.6f}"
    )

else:

    print(
        "Exact McNemar p:       "
        "not applicable "
        "(no discordant pairs)"
    )


# ============================================================
# CLEARANCE COMPARISON
# ============================================================

goal_clearance = (
    goal["minimum_clearance"]
    .to_numpy()
)

risk_clearance = (
    risk["minimum_clearance"]
    .to_numpy()
)

uniform_clearance = (
    uniform["minimum_clearance"]
    .to_numpy()
)


goal_risk_clearance_test = (
    stats.ttest_rel(
        goal_clearance,
        risk_clearance
    )
)


print("\nCLEARANCE")

print("----------------------------------------")

print(
    f"Uniform mean:          "
    f"{uniform_clearance.mean():.5f}"
)

print(
    f"Goal-aware mean:       "
    f"{goal_clearance.mean():.5f}"
)

print(
    f"Risk-aware mean:       "
    f"{risk_clearance.mean():.5f}"
)

clearance_difference = (
    risk_clearance.mean()
    - goal_clearance.mean()
)

print(
    f"Risk minus goal:       "
    f"{clearance_difference:+.5f}"
)

print(
    f"Goal vs risk paired "
    f"t-test p:             "
    f"{goal_risk_clearance_test.pvalue:.3e}"
)


# ============================================================
# FINAL ERROR COMPARISON
# ============================================================

print("\nFINAL ERROR")

print("----------------------------------------")


for controller in [
    "uniform",
    "goal",
    "risk"
]:

    d = get_controller_data(
        "stress",
        controller
    )

    print(
        f"{controller.capitalize():10s}: "
        f"{d['final_error'].mean():.5f}"
    )


# ============================================================
# VIOLATING TRIALS
# ============================================================

print("\n")
print("====================================================")
print(" GOAL-AWARE VIOLATION TRIALS UNDER STRESS")
print("====================================================")


violating_goal = goal[
    goal["violation"] == True
]


if len(violating_goal) == 0:

    print(
        "No goal-aware violations."
    )

else:

    for _, row in violating_goal.iterrows():

        trial = int(
            row["trial"]
        )

        corresponding_risk = risk[
            risk["trial"]
            == trial
        ].iloc[0]

        corresponding_uniform = uniform[
            uniform["trial"]
            == trial
        ].iloc[0]


        print(
            f"Trial {trial:03d} | "
            f"Seed {int(row['task_seed'])} | "
            f"Goal clearance "
            f"{row['minimum_clearance']:.5f} | "
            f"Risk clearance "
            f"{corresponding_risk['minimum_clearance']:.5f} | "
            f"Uniform clearance "
            f"{corresponding_uniform['minimum_clearance']:.5f}"
        )


# ============================================================
# CHECK DATA INTEGRITY
# ============================================================

print("\n")
print("====================================================")
print(" DATA INTEGRITY")
print("====================================================")


expected_rows = (
    2
    * 100
    * 3
)


print(
    f"Expected rows:         "
    f"{expected_rows}"
)

print(
    f"Actual rows:           "
    f"{len(df)}"
)


duplicate_count = (
    df.duplicated(
        subset=[
            "regime",
            "trial",
            "controller"
        ]
    ).sum()
)


print(
    f"Duplicate experiment "
    f"rows:                 "
    f"{duplicate_count}"
)


counts = (
    df.groupby(
        [
            "regime",
            "controller"
        ]
    )
    .size()
)


print("\nRows per condition:")

print(counts)


print("\n====================================================")
print(" ANALYSIS COMPLETE")
print("====================================================\n")
