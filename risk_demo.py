import time
import numpy as np
import pybullet as p

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# SETTINGS
# ============================================================

COARSE_SCALE = 0.60
FINE_SCALE = 0.30

GOAL_FINE_DISTANCE = 0.15

# Critical-anatomy model.
#
# All coordinates here are in SurRoL's scaled simulation space.
VESSEL_OFFSET = 0.08
RISK_RADIUS = 0.12


# ============================================================
# GEOMETRY
# ============================================================

def make_perpendicular(direction):
    """
    Produce a unit vector perpendicular to the start-goal
    direction in the XY plane.
    """

    perpendicular = np.array([
        -direction[1],
        direction[0],
        0.0
    ])

    norm = np.linalg.norm(perpendicular)

    if norm < 1e-8:
        return np.array([0.0, 1.0, 0.0])

    return perpendicular / norm


def distance_to_vessel(position, vessel_position):
    return np.linalg.norm(position - vessel_position)


# ============================================================
# CONTROLLER
# ============================================================

def risk_aware_action(obs, vessel_position):

    current = obs["achieved_goal"]
    target = obs["desired_goal"]

    error = target - current

    goal_distance = np.linalg.norm(error)

    vessel_distance = distance_to_vessel(
        current,
        vessel_position
    )

    delta_pos = error / 0.01

    if np.abs(delta_pos).max() > 1:
        delta_pos /= np.abs(delta_pos).max()

    # Precision is required if:
    #
    # 1. We are close to the critical anatomy, OR
    # 2. We are close to the final surgical target.
    if (
        vessel_distance < RISK_RADIUS
        or goal_distance < GOAL_FINE_DISTANCE
    ):

        scale = FINE_SCALE
        mode = "FINE"

    else:

        scale = COARSE_SCALE
        mode = "COARSE"

    delta_pos *= scale

    action = np.array([
        delta_pos[0],
        delta_pos[1],
        delta_pos[2],
        0.0,
        0.0
    ])

    return action, mode, goal_distance, vessel_distance


# ============================================================
# ENVIRONMENT
# ============================================================

env = NeedleReach(render_mode="human")

np.random.seed(1000)

obs = env.reset()


start = obs["achieved_goal"].copy()
target = obs["desired_goal"].copy()


# ============================================================
# CREATE CRITICAL ANATOMY
# ============================================================

trajectory = target - start

direction = trajectory / np.linalg.norm(trajectory)

midpoint = (start + target) / 2.0

perpendicular = make_perpendicular(direction)

vessel_position = (
    midpoint
    + perpendicular * VESSEL_OFFSET
)


# ============================================================
# DRAW VESSEL
# ============================================================

# Red sphere represents critical anatomy.
visual_shape = p.createVisualShape(
    shapeType=p.GEOM_SPHERE,
    radius=0.035,
    rgbaColor=[1.0, 0.0, 0.0, 0.9]
)

vessel_id = p.createMultiBody(
    baseMass=0,
    baseVisualShapeIndex=visual_shape,
    basePosition=vessel_position
)


# Draw the larger risk boundary.
risk_visual = p.createVisualShape(
    shapeType=p.GEOM_SPHERE,
    radius=RISK_RADIUS,
    rgbaColor=[1.0, 0.0, 0.0, 0.15]
)

risk_id = p.createMultiBody(
    baseMass=0,
    baseVisualShapeIndex=risk_visual,
    basePosition=vessel_position
)


# ============================================================
# PRINT GEOMETRY
# ============================================================

print("\n==============================================")
print(" RISK-AWARE PRECISION DEMO")
print("==============================================")

print("Start:")
print(np.round(start, 4))

print("\nTarget:")
print(np.round(target, 4))

print("\nCritical anatomy:")
print(np.round(vessel_position, 4))

print(f"\nRisk radius: {RISK_RADIUS}")

print("==============================================\n")


# Give you time to bring the PyBullet window forward.
time.sleep(3)


# ============================================================
# RUN
# ============================================================

previous_mode = None

minimum_clearance = float("inf")


for step in range(100):

    (
        action,
        mode,
        goal_distance,
        vessel_distance
    ) = risk_aware_action(
        obs,
        vessel_position
    )

    minimum_clearance = min(
        minimum_clearance,
        vessel_distance
    )

    # Print mode switches clearly.
    if mode != previous_mode:

        print(
            f"\n>>> SWITCHED TO {mode} MODE "
            f"at step {step}"
        )

        previous_mode = mode

    print(
        f"Step {step:02d} | "
        f"Mode {mode:6s} | "
        f"Goal dist {goal_distance:.4f} | "
        f"Vessel dist {vessel_distance:.4f}"
    )

    obs, reward, done, info = env.step(action)

    time.sleep(0.25)

    if info["is_success"]:

        print("\nSUCCESS")

        print(
            f"Minimum distance to critical anatomy: "
            f"{minimum_clearance:.4f}"
        )

        time.sleep(4)

        break


env.close()
