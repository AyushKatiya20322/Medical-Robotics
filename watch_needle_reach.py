import time
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


env = NeedleReach(render_mode="human")

obs = env.reset()

print("\n==============================")
print(" NeedleReach Slow Demo")
print("==============================\n")

for step in range(100):

    # Calculate current distance to target
    distance = np.linalg.norm(
        obs["desired_goal"] - obs["achieved_goal"]
    )

    # SurRoL's built-in expert controller
    action = env.get_oracle_action(obs)

    print(
        f"Step {step:02d} | "
        f"Distance = {distance:.4f} | "
        f"Action = {np.round(action[:3], 3)}"
    )

    # Move the surgical robot
    obs, reward, done, info = env.step(action)

    # IMPORTANT:
    # Slow simulation down so we can actually watch it
    time.sleep(0.20)

    if info["is_success"]:
        final_distance = np.linalg.norm(
            obs["desired_goal"] - obs["achieved_goal"]
        )

        print("\nSUCCESS!")
        print(f"Final distance = {final_distance:.4f}")
        print(f"Steps required = {step + 1}")

        # Keep window open briefly
        time.sleep(3)
        break


env.close()
