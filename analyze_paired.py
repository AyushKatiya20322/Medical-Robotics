import pandas as pd
import numpy as np
from scipy import stats


# ============================================================
# LOAD DATA
# ============================================================

FILE = "project/paired_results.csv"

df = pd.read_csv(FILE)

print("\n==============================================")
print(" PAIRED EXPERIMENT ANALYSIS")
print("==============================================")

print(f"Trials loaded: {len(df)}")


# ============================================================
# BASIC RESULTS
# ============================================================

baseline_steps = df["baseline_steps"].to_numpy()
adaptive_steps = df["adaptive_steps"].to_numpy()

baseline_error = df["baseline_final_error"].to_numpy()
adaptive_error = df["adaptive_final_error"].to_numpy()

baseline_path = df["baseline_path_length"].to_numpy()
adaptive_path = df["adaptive_path_length"].to_numpy()

baseline_runtime = df["baseline_runtime"].to_numpy()
adaptive_runtime = df["adaptive_runtime"].to_numpy()


print("\nSUCCESS")
print("----------------------------------------------")

baseline_success = df["baseline_success"].mean() * 100
adaptive_success = df["adaptive_success"].mean() * 100

print(f"Baseline success:       {baseline_success:.1f}%")
print(f"Adaptive success:       {adaptive_success:.1f}%")


# ============================================================
# CONTROL STEPS
# ============================================================

step_difference = baseline_steps - adaptive_steps

step_reduction = (
    step_difference.mean()
    / baseline_steps.mean()
    * 100
)


print("\nCONTROL STEPS")
print("----------------------------------------------")

print(f"Baseline mean:          {baseline_steps.mean():.3f}")
print(f"Adaptive mean:          {adaptive_steps.mean():.3f}")

print(f"Mean steps saved:       {step_difference.mean():.3f}")
print(f"Median steps saved:     {np.median(step_difference):.3f}")

print(f"Minimum steps saved:    {step_difference.min()}")
print(f"Maximum steps saved:    {step_difference.max()}")

print(f"Relative reduction:     {step_reduction:.2f}%")


# ============================================================
# FINAL ERROR
# ============================================================

error_difference = adaptive_error - baseline_error

error_change_percent = (
    error_difference.mean()
    / baseline_error.mean()
    * 100
)


print("\nFINAL POSITION ERROR")
print("----------------------------------------------")

print(f"Baseline mean:          {baseline_error.mean():.6f}")
print(f"Adaptive mean:          {adaptive_error.mean():.6f}")

print(
    f"Mean difference:        "
    f"{error_difference.mean():+.6f}"
)

print(
    f"Relative change:        "
    f"{error_change_percent:+.2f}%"
)


# ============================================================
# PATH LENGTH
# ============================================================

path_difference = adaptive_path - baseline_path


print("\nPATH LENGTH")
print("----------------------------------------------")

print(f"Baseline mean:          {baseline_path.mean():.6f}")
print(f"Adaptive mean:          {adaptive_path.mean():.6f}")

print(
    f"Mean difference:        "
    f"{path_difference.mean():+.6f}"
)


# ============================================================
# RUNTIME
# ============================================================

runtime_difference = baseline_runtime - adaptive_runtime

runtime_reduction = (
    runtime_difference.mean()
    / baseline_runtime.mean()
    * 100
)


print("\nRUNTIME")
print("----------------------------------------------")

print(f"Baseline mean:          {baseline_runtime.mean():.6f}s")
print(f"Adaptive mean:          {adaptive_runtime.mean():.6f}s")

print(
    f"Mean time saved:        "
    f"{runtime_difference.mean():.6f}s"
)

print(
    f"Relative reduction:     "
    f"{runtime_reduction:.2f}%"
)


# ============================================================
# PAIRED STATISTICAL TESTS
# ============================================================

print("\nPAIRED STATISTICAL TESTS")
print("----------------------------------------------")

# Paired t-test for control steps
step_t = stats.ttest_rel(
    baseline_steps,
    adaptive_steps
)

# Wilcoxon signed-rank test
step_w = stats.wilcoxon(
    baseline_steps,
    adaptive_steps
)

# Error comparison
error_t = stats.ttest_rel(
    baseline_error,
    adaptive_error
)

error_w = stats.wilcoxon(
    baseline_error,
    adaptive_error
)


print("Control steps:")
print(f"  Paired t-test p:      {step_t.pvalue:.3e}")
print(f"  Wilcoxon p:           {step_w.pvalue:.3e}")

print()

print("Final error:")
print(f"  Paired t-test p:      {error_t.pvalue:.3e}")
print(f"  Wilcoxon p:           {error_w.pvalue:.3e}")


# ============================================================
# EFFECT SIZE
# ============================================================

# Cohen's dz for paired observations.
step_diff_for_effect = baseline_steps - adaptive_steps

cohens_dz = (
    step_diff_for_effect.mean()
    / step_diff_for_effect.std(ddof=1)
)


print("\nEFFECT SIZE")
print("----------------------------------------------")

print(
    f"Cohen's dz "
    f"(steps):              {cohens_dz:.3f}"
)


# ============================================================
# ADAPTIVE MODE USAGE
# ============================================================

print("\nADAPTIVE MODE USAGE")
print("----------------------------------------------")

print(
    f"Average coarse steps:   "
    f"{df['adaptive_coarse_steps'].mean():.3f}"
)

print(
    f"Average fine steps:     "
    f"{df['adaptive_fine_steps'].mean():.3f}"
)


# ============================================================
# CHECK PAIRING
# ============================================================

print("\nPAIRING CHECK")
print("----------------------------------------------")

print(
    f"Initial distance mean:  "
    f"{df['initial_distance'].mean():.6f}"
)

print(
    f"Seeds unique:           "
    f"{df['seed'].nunique()} / {len(df)}"
)


# ============================================================
# OUTLIERS
# ============================================================

df["error_difference"] = (
    df["adaptive_final_error"]
    - df["baseline_final_error"]
)

largest_error_changes = df.reindex(
    df["error_difference"].abs()
    .sort_values(ascending=False)
    .index
).head(5)


print("\nLARGEST ERROR DIFFERENCES")
print("----------------------------------------------")

for _, row in largest_error_changes.iterrows():

    print(
        f"Trial {int(row['trial']):03d} | "
        f"Seed {int(row['seed'])} | "
        f"Baseline {row['baseline_final_error']:.6f} | "
        f"Adaptive {row['adaptive_final_error']:.6f} | "
        f"Difference {row['error_difference']:+.6f}"
    )


print("\n==============================================")
print(" ANALYSIS COMPLETE")
print("==============================================\n")
