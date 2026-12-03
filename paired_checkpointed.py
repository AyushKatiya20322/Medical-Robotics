import os
import csv
import time
import gc
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# SETTINGS
# ============================================================

TOTAL_TRIALS = 100
BATCH_SIZE = 20
MAX_STEPS = 100

SWITCH_DISTANCE = 0.15
COARSE_ACTION_SCALE = 0.60
FINE_ACTION_SCALE = 0.30

BASE_SEED = 1000

OUTPUT_FILE = "project/paired_results.csv"


# ============================================================
# CONTROLLERS
# ============================================================

def baseline_controller(env, obs):
    return env.get_oracle_action(obs)


def adaptive_controller(obs):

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

        else:

            action, mode = adaptive_controller(obs)

            if mode == "COARSE":
                coarse_steps += 1
            else:
                fine_steps += 1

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
# CSV SETUP
# ============================================================

fieldnames = [
    "trial",
    "seed",
    "initial_distance",

    "baseline_success",
    "adaptive_success",

    "baseline_steps",
    "adaptive_steps",
    "steps_saved",

    "baseline_final_error",
    "adaptive_final_error",

    "baseline_path_length",
    "adaptive_path_length",

    "baseline_runtime",
    "adaptive_runtime",

    "adaptive_coarse_steps",
    "adaptive_fine_steps"
]


# Start fresh.
if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)


with open(OUTPUT_FILE, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()


# ============================================================
# RUN EXPERIMENT IN BATCHES
# ============================================================

print("\n==============================================")
print(" CHECKPOINTED PAIRED EXPERIMENT")
print("==============================================")
print(f"Total trials:     {TOTAL_TRIALS}")
print(f"Batch size:       {BATCH_SIZE}")
print(f"Output:           {OUTPUT_FILE}")
print("==============================================\n")


for batch_start in range(0, TOTAL_TRIALS, BATCH_SIZE):

    batch_end = min(
        batch_start + BATCH_SIZE,
        TOTAL_TRIALS
    )

    print(
        f"\n--- Batch "
        f"{batch_start + 1}-{batch_end} ---"
    )

    # Create a fresh simulator for this batch.
    env = NeedleReach(render_mode=None)

    for trial in range(batch_start, batch_end):

        seed = BASE_SEED + trial

        baseline = run_trial(
            env,
            "baseline",
            seed
        )

        adaptive = run_trial(
            env,
            "adaptive",
            seed
        )

        row = {
            "trial": trial + 1,
            "seed": seed,

            "initial_distance":
                baseline["initial_distance"],

            "baseline_success":
                baseline["success"],

            "adaptive_success":
                adaptive["success"],

            "baseline_steps":
                baseline["steps"],

            "adaptive_steps":
                adaptive["steps"],

            "steps_saved":
                baseline["steps"]
                - adaptive["steps"],

            "baseline_final_error":
                baseline["final_error"],

            "adaptive_final_error":
                adaptive["final_error"],

            "baseline_path_length":
                baseline["path_length"],

            "adaptive_path_length":
                adaptive["path_length"],

            "baseline_runtime":
                baseline["runtime"],

            "adaptive_runtime":
                adaptive["runtime"],

            "adaptive_coarse_steps":
                adaptive["coarse_steps"],

            "adaptive_fine_steps":
                adaptive["fine_steps"]
        }

        # SAVE THIS TRIAL IMMEDIATELY.
        with open(
            OUTPUT_FILE,
            "a",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writerow(row)

        print(
            f"Trial {trial + 1:03d} | "
            f"B {baseline['steps']:02d} | "
            f"A {adaptive['steps']:02d} | "
            f"Saved "
            f"{baseline['steps'] - adaptive['steps']:+d}"
        )

    # Completely close this simulator batch.
    env.close()
    del env

    # Ask Python to clean unused objects.
    gc.collect()

    print(
        f"Saved through trial {batch_end}."
    )


print("\n==============================================")
print(" DATA COLLECTION COMPLETE")
print("==============================================")
print(f"Results saved to: {OUTPUT_FILE}")
print("==============================================\n")
