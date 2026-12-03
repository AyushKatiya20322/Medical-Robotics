import time
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# -----------------------------
# Experiment settings
# -----------------------------

NUM_TRIALS = 20
MAX_STEPS = 100


# -----------------------------
# Create environment
# -----------------------------

# No GUI because we want to run many trials quickly.
env = NeedleReach(render_mode=None)


# Store results from every trial.
results = []


print("\n==========================================")
print(" NeedleReach Baseline Experiment")
print("==========================================")
print(f"Number of trials: {NUM_TRIALS}\n")


# -----------------------------
# Run trials
# -----------------------------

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

    start_time = time.perf_counter()

    for step in range(MAX_STEPS):

        # Use SurRoL's original expert controller.
        action = env.get_oracle_action(obs)

        # Execute one control step.
        obs, reward, done, info = env.step(action)

        current_position = obs["achieved_goal"].copy()

        # Distance traveled during this control step.
        movement = np.linalg.norm(
            current_position - previous_position
        )

        path_length += movement
        previous_position = current_position.copy()

        # Check whether SurRoL considers the task successful.
        if info["is_success"]:
            success = True
            steps_used = step + 1
            break

    else:
        # Reached MAX_STEPS without success.
        steps_used = MAX_STEPS

    elapsed_time = time.perf_counter() - start_time

    final_distance = np.linalg.norm(
        obs["desired_goal"] - obs["achieved_goal"]
    )

    results.append({
        "trial": trial + 1,
        "success": success,
        "steps": steps_used,
        "initial_distance": initial_distance,
        "final_distance": final_distance,
        "path_length": path_length,
        "time": elapsed_time
    })

    print(
        f"Trial {trial + 1:02d} | "
        f"Success: {success} | "
        f"Steps: {steps_used:02d} | "
        f"Initial: {initial_distance:.4f} | "
        f"Final: {final_distance:.4f} | "
        f"Path: {path_length:.4f} | "
        f"Time: {elapsed_time:.4f}s"
    )


# -----------------------------
# Summarize results
# -----------------------------

successes = [r["success"] for r in results]
steps = [r["steps"] for r in results]
initial_distances = [r["initial_distance"] for r in results]
final_distances = [r["final_distance"] for r in results]
path_lengths = [r["path_length"] for r in results]
times = [r["time"] for r in results]


success_rate = np.mean(successes) * 100


print("\n==========================================")
print(" BASELINE RESULTS")
print("==========================================")

print(f"Success rate:          {success_rate:.1f}%")
print(f"Average steps:         {np.mean(steps):.2f}")
print(f"Std steps:             {np.std(steps):.2f}")

print(f"Average initial dist:  {np.mean(initial_distances):.4f}")
print(f"Average final error:   {np.mean(final_distances):.4f}")

print(f"Average path length:   {np.mean(path_lengths):.4f}")
print(f"Average runtime:       {np.mean(times):.4f}s")

print("==========================================\n")


env.close()
