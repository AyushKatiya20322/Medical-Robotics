import time
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# Experiment settings
# ============================================================

NUM_TRIALS = 20
MAX_STEPS = 100

# Distance at which we switch from coarse to fine control.
SWITCH_DISTANCE = 0.15

# Original SurRoL oracle has maximum action magnitude 0.3.
#
# Far from target:
#     allow larger movements
#
# Near target:
#     return to original precise movement size
COARSE_ACTION_SCALE = 0.60
FINE_ACTION_SCALE = 0.30


# ============================================================
# Adaptive precision controller
# ============================================================

def get_adaptive_action(obs):

    error = obs["desired_goal"] - obs["achieved_goal"]

    distance = np.linalg.norm(error)

    # SurRoL converts action values into physical movement later.
    delta_pos = error / 0.01

    # Normalize so the largest component has magnitude <= 1.
    if np.abs(delta_pos).max() > 1:
        delta_pos /= np.abs(delta_pos).max()

    # --------------------------------------------------------
    # THIS IS OUR ADAPTIVE-PRECISION IDEA
    # --------------------------------------------------------

    if distance > SWITCH_DISTANCE:

        # FAR FROM TARGET
        # Lower precision requirement.
        # Make larger movements.
        scale = COARSE_ACTION_SCALE
        mode = "COARSE"

    else:

        # NEAR TARGET
        # Precision matters.
        # Use the original SurRoL movement scale.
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
# Create environment
# ============================================================

env = NeedleReach(render_mode=None)

results = []


print("\n==========================================")
print(" NeedleReach Adaptive Precision Experiment")
print("==========================================")
print(f"Number of trials:   {NUM_TRIALS}")
print(f"Switch distance:    {SWITCH_DISTANCE}")
print(f"Coarse scale:       {COARSE_ACTION_SCALE}")
print(f"Fine scale:         {FINE_ACTION_SCALE}")
print()


# ============================================================
# Run trials
# ============================================================

for trial in range(NUM_TRIALS):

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

        action, mode = get_adaptive_action(obs)

        if mode == "COARSE":
            coarse_steps += 1
        else:
            fine_steps += 1

        obs, reward, done, info = env.step(action)

        current_position = obs["achieved_goal"].copy()

        movement = np.linalg.norm(
            current_position - previous_position
        )

        path_length += movement

        previous_position = current_position.copy()

        if info["is_success"]:
            success = True
            steps_used = step + 1
            break

    else:
        steps_used = MAX_STEPS

    elapsed_time = time.perf_counter() - start_time

    final_distance = np.linalg.norm(
        obs["desired_goal"] - obs["achieved_goal"]
    )

    results.append({
        "trial": trial + 1,
        "success": success,
        "steps": steps_used,
        "coarse_steps": coarse_steps,
        "fine_steps": fine_steps,
        "initial_distance": initial_distance,
        "final_distance": final_distance,
        "path_length": path_length,
        "time": elapsed_time
    })

    print(
        f"Trial {trial + 1:02d} | "
        f"Success: {success} | "
        f"Steps: {steps_used:02d} | "
        f"Coarse: {coarse_steps:02d} | "
        f"Fine: {fine_steps:02d} | "
        f"Initial: {initial_distance:.4f} | "
        f"Final: {final_distance:.4f} | "
        f"Path: {path_length:.4f}"
    )


# ============================================================
# Summary
# ============================================================

successes = [r["success"] for r in results]
steps = [r["steps"] for r in results]

coarse_steps = [r["coarse_steps"] for r in results]
fine_steps = [r["fine_steps"] for r in results]

initial_distances = [r["initial_distance"] for r in results]
final_distances = [r["final_distance"] for r in results]
path_lengths = [r["path_length"] for r in results]
times = [r["time"] for r in results]


success_rate = np.mean(successes) * 100


print("\n==========================================")
print(" ADAPTIVE PRECISION RESULTS")
print("==========================================")

print(f"Success rate:          {success_rate:.1f}%")

print(f"Average steps:         {np.mean(steps):.2f}")
print(f"Std steps:             {np.std(steps):.2f}")

print(f"Average coarse steps:  {np.mean(coarse_steps):.2f}")
print(f"Average fine steps:    {np.mean(fine_steps):.2f}")

print(f"Average initial dist:  {np.mean(initial_distances):.4f}")
print(f"Average final error:   {np.mean(final_distances):.4f}")

print(f"Average path length:   {np.mean(path_lengths):.4f}")
print(f"Average runtime:       {np.mean(times):.4f}s")

print("==========================================\n")


env.close()
