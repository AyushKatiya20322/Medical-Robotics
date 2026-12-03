import time
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# SETTINGS
# ============================================================

NUM_TRIALS = 100
MAX_STEPS = 100

SWITCH_DISTANCE = 0.15
COARSE_ACTION_SCALE = 0.60
FINE_ACTION_SCALE = 0.30

BASE_SEED = 1000


# ============================================================
# CONTROLLERS
# ============================================================

def baseline_controller(env, obs):
    """
    Original SurRoL oracle controller.
    """
    return env.get_oracle_action(obs)


def adaptive_controller(obs):
    """
    Our adaptive-precision controller.

    Far from target:
        larger movements

    Near target:
        original smaller movements
    """

    error = obs["desired_goal"] - obs["achieved_goal"]

    distance = np.linalg.norm(error)

    delta_pos = error / 0.01

    if np.abs(delta_pos).max() > 1:
        delta_pos /= np.abs(delta_pos).max()

    if distance > SWITCH_DISTANCE:
        scale = COARSE_ACTION_SCALE
        mode = "COARSE"
    else:
        scale = FINE_ACTION_SCALE
        mode = "FINE"

    delta_pos *= scale

    action = np.array([
        delta_pos[0],
        delta_pos[1],
        delta_pos[2],
        0.0,
        0.0
    ])

    return action, mode


# ============================================================
# RUN ONE TRIAL
# ============================================================

def run_trial(env, controller_name, seed):

    # Reset NumPy's random generator.
    #
    # NeedleReach uses np.random when placing the needle.
    # Therefore using the same seed gives the controllers
    # the same randomized task.
    np.random.seed(seed)

    obs = env.reset()

    initial_position = obs["achieved_goal"].copy()
    target_position = obs["desired_goal"].copy()

    initial_distance = np.linalg.norm(
        target_position - initial_position
    )

    previous_position = initial_position.copy()

    path_length = 0.0
    success = False

    coarse_steps = 0
    fine_steps = 0

    start_time = time.perf_counter()

    for step in range(MAX_STEPS):

        if controller_name == "baseline":

            action = baseline_controller(env, obs)

        elif controller_name == "adaptive":

            action, mode = adaptive_controller(obs)

            if mode == "COARSE":
                coarse_steps += 1
            else:
                fine_steps += 1

        else:
            raise ValueError("Unknown controller")

        obs, reward, done, info = env.step(action)

        current_position = obs["achieved_goal"].copy()

        path_length += np.linalg.norm(
            current_position - previous_position
        )

        previous_position = current_position.copy()

        if info["is_success"]:
            success = True
            steps_used = step + 1
            break

    else:
        steps_used = MAX_STEPS

    elapsed_time = time.perf_counter() - start_time

    final_error = np.linalg.norm(
        obs["desired_goal"] - obs["achieved_goal"]
    )

    return {
        "success": success,
        "steps": steps_used,
        "initial_distance": initial_distance,
        "final_error": final_error,
        "path_length": path_length,
        "runtime": elapsed_time,
        "coarse_steps": coarse_steps,
        "fine_steps": fine_steps
    }


# ============================================================
# CREATE ENVIRONMENT
# ============================================================

env = NeedleReach(render_mode=None)


baseline_results = []
adaptive_results = []


print("\n====================================================")
print(" PAIRED ADAPTIVE-PRECISION EXPERIMENT")
print("====================================================")
print(f"Trials:             {NUM_TRIALS}")
print(f"Switch distance:    {SWITCH_DISTANCE}")
print(f"Baseline scale:     0.30")
print(f"Coarse scale:       {COARSE_ACTION_SCALE}")
print(f"Fine scale:         {FINE_ACTION_SCALE}")
print("====================================================\n")


# ============================================================
# RUN PAIRED TRIALS
# ============================================================

for trial in range(NUM_TRIALS):

    seed = BASE_SEED + trial

    baseline = run_trial(
        env,
        controller_name="baseline",
        seed=seed
    )

    adaptive = run_trial(
        env,
        controller_name="adaptive",
        seed=seed
    )

    baseline_results.append(baseline)
    adaptive_results.append(adaptive)

    step_saving = baseline["steps"] - adaptive["steps"]

    print(
        f"Trial {trial + 1:03d} | "
        f"Seed {seed} | "
        f"Initial {baseline['initial_distance']:.4f} | "
        f"B steps {baseline['steps']:02d} | "
        f"A steps {adaptive['steps']:02d} | "
        f"Saved {step_saving:+d} | "
        f"B err {baseline['final_error']:.4f} | "
        f"A err {adaptive['final_error']:.4f}"
    )


# ============================================================
# CONVERT RESULTS
# ============================================================

baseline_steps = np.array([
    r["steps"] for r in baseline_results
])

adaptive_steps = np.array([
    r["steps"] for r in adaptive_results
])


baseline_errors = np.array([
    r["final_error"] for r in baseline_results
])

adaptive_errors = np.array([
    r["final_error"] for r in adaptive_results
])


baseline_paths = np.array([
    r["path_length"] for r in baseline_results
])

adaptive_paths = np.array([
    r["path_length"] for r in adaptive_results
])


baseline_times = np.array([
    r["runtime"] for r in baseline_results
])

adaptive_times = np.array([
    r["runtime"] for r in adaptive_results
])


baseline_success = np.array([
    r["success"] for r in baseline_results
])

adaptive_success = np.array([
    r["success"] for r in adaptive_results
])


coarse_steps = np.array([
    r["coarse_steps"] for r in adaptive_results
])

fine_steps = np.array([
    r["fine_steps"] for r in adaptive_results
])


# ============================================================
# CALCULATIONS
# ============================================================

step_reduction = (
    (baseline_steps.mean() - adaptive_steps.mean())
    / baseline_steps.mean()
    * 100
)

runtime_reduction = (
    (baseline_times.mean() - adaptive_times.mean())
    / baseline_times.mean()
    * 100
)

error_change = (
    (adaptive_errors.mean() - baseline_errors.mean())
    / baseline_errors.mean()
    * 100
)


# ============================================================
# RESULTS
# ============================================================

print("\n====================================================")
print(" FINAL PAIRED RESULTS")
print("====================================================")

print("\nSUCCESS")
print("----------------------------------------")
print(
    f"Baseline success:       "
    f"{baseline_success.mean() * 100:.1f}%"
)
print(
    f"Adaptive success:       "
    f"{adaptive_success.mean() * 100:.1f}%"
)


print("\nCONTROL STEPS")
print("----------------------------------------")
print(
    f"Baseline mean steps:    "
    f"{baseline_steps.mean():.2f}"
)
print(
    f"Adaptive mean steps:    "
    f"{adaptive_steps.mean():.2f}"
)
print(
    f"Step reduction:         "
    f"{step_reduction:.2f}%"
)


print("\nPRECISION")
print("----------------------------------------")
print(
    f"Baseline final error:   "
    f"{baseline_errors.mean():.5f}"
)
print(
    f"Adaptive final error:   "
    f"{adaptive_errors.mean():.5f}"
)
print(
    f"Relative error change:  "
    f"{error_change:+.2f}%"
)


print("\nPATH")
print("----------------------------------------")
print(
    f"Baseline path length:   "
    f"{baseline_paths.mean():.5f}"
)
print(
    f"Adaptive path length:   "
    f"{adaptive_paths.mean():.5f}"
)


print("\nRUNTIME")
print("----------------------------------------")
print(
    f"Baseline runtime:       "
    f"{baseline_times.mean():.5f}s"
)
print(
    f"Adaptive runtime:       "
    f"{adaptive_times.mean():.5f}s"
)
print(
    f"Runtime reduction:      "
    f"{runtime_reduction:.2f}%"
)


print("\nADAPTIVE MODE USAGE")
print("----------------------------------------")
print(
    f"Average coarse steps:   "
    f"{coarse_steps.mean():.2f}"
)
print(
    f"Average fine steps:     "
    f"{fine_steps.mean():.2f}"
)


print("\nPAIRED DIFFERENCES")
print("----------------------------------------")

step_difference = baseline_steps - adaptive_steps
error_difference = adaptive_errors - baseline_errors

print(
    f"Mean steps saved:       "
    f"{step_difference.mean():.2f}"
)

print(
    f"Min steps saved:        "
    f"{step_difference.min()}"
)

print(
    f"Max steps saved:        "
    f"{step_difference.max()}"
)

print(
    f"Mean error difference:  "
    f"{error_difference.mean():+.5f}"
)


print("====================================================\n")


env.close()
