import time
import numpy as np
import pybullet as p

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# DYNAMIC RISK-AWARE SURGICAL ROBOT DEMO
# ============================================================

# -----------------------------
# Controller settings
# -----------------------------

FINE_SCALE = 0.30
COARSE_SCALE = 0.60

GOAL_FINE_DISTANCE = 0.15


# -----------------------------
# Dynamic anatomy settings
# -----------------------------

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06

RISK_RADIUS = 0.11


# Amplitude of anatomical motion
MOTION_AMPLITUDE = 0.04

# Number of simulation/control steps required for
# one complete oscillation.
MOTION_PERIOD_STEPS = 24


# -----------------------------
# Demo settings
# -----------------------------

MAX_STEPS = 100

STEP_DELAY = 0.30

TASK_SEED = 1000


# ============================================================
# GEOMETRY
# ============================================================

def normalize(vector):

    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        return vector

    return vector / norm


def make_perpendicular(direction):
    """
    Create a direction perpendicular to the start-goal
    trajectory in the XY plane.
    """

    perpendicular = np.array([
        -direction[1],
        direction[0],
        0.0
    ])

    norm = np.linalg.norm(perpendicular)

    if norm < 1e-8:

        return np.array([
            0.0,
            1.0,
            0.0
        ])

    return perpendicular / norm


# ============================================================
# DYNAMIC ANATOMY MODEL
# ============================================================

def anatomy_position(
    step,
    center,
    motion_direction
):
    """
    Sinusoidal anatomical motion.

    p(t) = center + A sin(2*pi*t/T) * direction
    """

    phase = (
        2.0
        * np.pi
        * step
        / MOTION_PERIOD_STEPS
    )

    displacement = (
        MOTION_AMPLITUDE
        * np.sin(phase)
    )

    position = (
        center
        + displacement
        * motion_direction
    )

    return position


def predict_anatomy_position(
    next_step,
    center,
    motion_direction
):
    """
    Predict anatomy position at the next control step.

    Because this first demo uses a known sinusoidal motion,
    prediction is exact.
    """

    return anatomy_position(
        next_step,
        center,
        motion_direction
    )


# ============================================================
# MINIMUM DISTANCE BETWEEN TWO MOVING OBJECTS
# ============================================================

def moving_segment_distance(
    robot_start,
    robot_end,
    anatomy_start,
    anatomy_end
):
    """
    Robot and anatomy both move during one timestep.

    Robot:
        r(lambda) = r0 + lambda * (r1-r0)

    Anatomy:
        a(lambda) = a0 + lambda * (a1-a0)

    We calculate the minimum distance between them for
    lambda in [0, 1].
    """

    relative_start = (
        robot_start
        - anatomy_start
    )

    relative_velocity = (
        (robot_end - robot_start)
        - (anatomy_end - anatomy_start)
    )

    denominator = np.dot(
        relative_velocity,
        relative_velocity
    )

    if denominator < 1e-12:

        return np.linalg.norm(
            relative_start
        )

    lambda_star = (
        -np.dot(
            relative_start,
            relative_velocity
        )
        / denominator
    )

    lambda_star = np.clip(
        lambda_star,
        0.0,
        1.0
    )

    closest_relative = (
        relative_start
        + lambda_star
        * relative_velocity
    )

    return np.linalg.norm(
        closest_relative
    )


# ============================================================
# PREDICTED ROBOT MOTION
# ============================================================

def predicted_robot_position(
    env,
    current,
    delta_pos,
    scale
):

    predicted_delta = (
        delta_pos
        * scale
    )

    predicted_motion = (
        predicted_delta
        * 0.01
        * env.SCALING
    )

    return (
        current
        + predicted_motion
    )


# ============================================================
# CONTROLLER
# ============================================================

def risk_aware_action(
    env,
    obs,
    anatomy_now,
    anatomy_next
):

    current = (
        obs["achieved_goal"].copy()
    )

    target = (
        obs["desired_goal"].copy()
    )


    # --------------------------------------------------------
    # Goal error
    # --------------------------------------------------------

    error = (
        target - current
    )

    goal_distance = np.linalg.norm(
        error
    )


    # --------------------------------------------------------
    # Direction toward target
    # --------------------------------------------------------

    delta_pos = (
        error / 0.01
    )

    if np.abs(delta_pos).max() > 1:

        delta_pos /= (
            np.abs(delta_pos).max()
        )


    # --------------------------------------------------------
    # Predict NEXT COARSE robot position
    # --------------------------------------------------------

    robot_predicted = (
        predicted_robot_position(
            env,
            current,
            delta_pos,
            COARSE_SCALE
        )
    )


    # --------------------------------------------------------
    # Predict minimum clearance while BOTH robot and
    # anatomy move during the next timestep.
    # --------------------------------------------------------

    predicted_clearance = (
        moving_segment_distance(
            current,
            robot_predicted,
            anatomy_now,
            anatomy_next
        )
    )


    current_clearance = (
        np.linalg.norm(
            current
            - anatomy_now
        )
    )


    # --------------------------------------------------------
    # CONTROL DECISION
    # --------------------------------------------------------

    if (
        predicted_clearance
        < RISK_RADIUS

        or current_clearance
        < RISK_RADIUS

        or goal_distance
        < GOAL_FINE_DISTANCE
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


    return (
        action,
        mode,
        scale,
        goal_distance,
        current_clearance,
        predicted_clearance,
        robot_predicted
    )


# ============================================================
# CREATE VISUAL ANATOMY
# ============================================================

def create_dynamic_anatomy(
    initial_position
):

    # --------------------------------------------------------
    # Orange warning/risk region
    # --------------------------------------------------------

    risk_visual = (
        p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=RISK_RADIUS,
            rgbaColor=[
                1.0,
                0.55,
                0.0,
                0.10
            ]
        )
    )


    risk_body = (
        p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=
                risk_visual,
            basePosition=
                initial_position.tolist()
        )
    )


    # --------------------------------------------------------
    # Red danger region
    # --------------------------------------------------------

    danger_visual = (
        p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=DANGER_RADIUS,
            rgbaColor=[
                1.0,
                0.0,
                0.0,
                0.18
            ]
        )
    )


    danger_body = (
        p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=
                danger_visual,
            basePosition=
                initial_position.tolist()
        )
    )


    # --------------------------------------------------------
    # Solid critical structure
    # --------------------------------------------------------

    anatomy_visual = (
        p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=0.025,
            rgbaColor=[
                0.85,
                0.0,
                0.0,
                1.0
            ]
        )
    )


    anatomy_body = (
        p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=
                anatomy_visual,
            basePosition=
                initial_position.tolist()
        )
    )


    return (
        anatomy_body,
        danger_body,
        risk_body
    )


# ============================================================
# MOVE VISUAL ANATOMY
# ============================================================

def move_anatomy_visuals(
    anatomy_body,
    danger_body,
    risk_body,
    position
):

    orientation = [
        0,
        0,
        0,
        1
    ]


    p.resetBasePositionAndOrientation(
        anatomy_body,
        position.tolist(),
        orientation
    )


    p.resetBasePositionAndOrientation(
        danger_body,
        position.tolist(),
        orientation
    )


    p.resetBasePositionAndOrientation(
        risk_body,
        position.tolist(),
        orientation
    )


# ============================================================
# ENVIRONMENT
# ============================================================

print("\n")
print("=" * 65)
print(" DYNAMIC CRITICAL-ANATOMY DEMO")
print("=" * 65)


env = NeedleReach(
    render_mode="human"
)


np.random.seed(
    TASK_SEED
)


obs = env.reset()


start = (
    obs["achieved_goal"].copy()
)

target = (
    obs["desired_goal"].copy()
)


# ============================================================
# BUILD DYNAMIC ANATOMY TRAJECTORY
# ============================================================

trajectory = (
    target - start
)

trajectory_direction = normalize(
    trajectory
)


midpoint = (
    start + target
) / 2.0


# Offset critical anatomy from the nominal robot trajectory.
perpendicular = make_perpendicular(
    trajectory_direction
)


anatomy_center = (
    midpoint
    + perpendicular
    * VESSEL_OFFSET
)


# ------------------------------------------------------------
# Anatomical motion direction
#
# For the first experiment, move the anatomy toward and away
# from the robot's nominal trajectory.
# ------------------------------------------------------------

motion_direction = (
    -perpendicular
)


initial_anatomy_position = (
    anatomy_position(
        0,
        anatomy_center,
        motion_direction
    )
)


# ============================================================
# CREATE VISUAL OBJECTS
# ============================================================

(
    anatomy_body,
    danger_body,
    risk_body
) = create_dynamic_anatomy(
    initial_anatomy_position
)


# ============================================================
# WORLD LABELS
# ============================================================

p.addUserDebugText(
    "START",
    start.tolist(),
    textColorRGB=[
        0.0,
        0.8,
        0.0
    ],
    textSize=1.2
)


p.addUserDebugText(
    "TARGET",
    target.tolist(),
    textColorRGB=[
        0.0,
        0.3,
        1.0
    ],
    textSize=1.2
)


# ============================================================
# PRINT PARAMETERS
# ============================================================

print(
    "Start:",
    np.round(
        start,
        4
    )
)

print(
    "Target:",
    np.round(
        target,
        4
    )
)

print(
    "Anatomy center:",
    np.round(
        anatomy_center,
        4
    )
)

print(
    "\nDynamic anatomy settings"
)

print(
    f"Nominal offset:      "
    f"{VESSEL_OFFSET}"
)

print(
    f"Motion amplitude:    "
    f"{MOTION_AMPLITUDE}"
)

print(
    f"Motion period:       "
    f"{MOTION_PERIOD_STEPS} steps"
)

print(
    f"Danger radius:       "
    f"{DANGER_RADIUS}"
)

print(
    f"Risk radius:         "
    f"{RISK_RADIUS}"
)

print(
    "\nController settings"
)

print(
    f"Coarse scale:        "
    f"{COARSE_SCALE}"
)

print(
    f"Fine scale:          "
    f"{FINE_SCALE}"
)

print(
    f"Goal fine distance:  "
    f"{GOAL_FINE_DISTANCE}"
)

print("=" * 65)


# Give you time to bring PyBullet forward.
time.sleep(3)


# ============================================================
# RUN
# ============================================================

minimum_dynamic_clearance = float(
    "inf"
)

previous_mode = None

previous_anatomy_position = (
    initial_anatomy_position.copy()
)


for step in range(MAX_STEPS):

    # --------------------------------------------------------
    # Current and predicted anatomy positions
    # --------------------------------------------------------

    anatomy_now = (
        anatomy_position(
            step,
            anatomy_center,
            motion_direction
        )
    )


    anatomy_next = (
        predict_anatomy_position(
            step + 1,
            anatomy_center,
            motion_direction
        )
    )


    # --------------------------------------------------------
    # Move visual anatomy
    # --------------------------------------------------------

    move_anatomy_visuals(
        anatomy_body,
        danger_body,
        risk_body,
        anatomy_now
    )


    # --------------------------------------------------------
    # Controller
    # --------------------------------------------------------

    (
        action,
        mode,
        scale,
        goal_distance,
        current_clearance,
        predicted_clearance,
        robot_predicted
    ) = risk_aware_action(
        env,
        obs,
        anatomy_now,
        anatomy_next
    )


    # --------------------------------------------------------
    # Mode change
    # --------------------------------------------------------

    if mode != previous_mode:

        print(
            "\n>>> SWITCHED TO "
            f"{mode} MODE "
            f"at step {step}"
        )

        previous_mode = mode


    # --------------------------------------------------------
    # Previous robot position
    # --------------------------------------------------------

    robot_before = (
        obs["achieved_goal"].copy()
    )


    # --------------------------------------------------------
    # Execute action
    # --------------------------------------------------------

    obs, reward, done, info = (
        env.step(action)
    )


    robot_after = (
        obs["achieved_goal"].copy()
    )


    # --------------------------------------------------------
    # TRUE dynamic clearance during this timestep
    # --------------------------------------------------------

    dynamic_clearance = (
        moving_segment_distance(
            robot_before,
            robot_after,
            anatomy_now,
            anatomy_next
        )
    )


    minimum_dynamic_clearance = min(
        minimum_dynamic_clearance,
        dynamic_clearance
    )


    # --------------------------------------------------------
    # Draw robot trajectory
    # --------------------------------------------------------

    if mode == "FINE":

        line_color = [
            0.0,
            0.9,
            0.2
        ]

    else:

        line_color = [
            1.0,
            0.55,
            0.0
        ]


    p.addUserDebugLine(
        robot_before.tolist(),
        robot_after.tolist(),
        lineColorRGB=line_color,
        lineWidth=4,
        lifeTime=0
    )


    # --------------------------------------------------------
    # Draw anatomy motion direction
    # --------------------------------------------------------

    p.addUserDebugLine(
        anatomy_now.tolist(),
        anatomy_next.tolist(),
        lineColorRGB=[
            1.0,
            0.0,
            0.0
        ],
        lineWidth=3,
        lifeTime=0.6
    )


    # --------------------------------------------------------
    # Draw predicted coarse robot movement
    # --------------------------------------------------------

    p.addUserDebugLine(
        robot_before.tolist(),
        robot_predicted.tolist(),
        lineColorRGB=[
            0.2,
            0.5,
            1.0
        ],
        lineWidth=2,
        lifeTime=0.6
    )


    # --------------------------------------------------------
    # Safety status
    # --------------------------------------------------------

    if (
        dynamic_clearance
        < DANGER_RADIUS
    ):

        safety = "DANGER"

    elif (
        dynamic_clearance
        < RISK_RADIUS
    ):

        safety = "RISK"

    else:

        safety = "SAFE"


    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print(
        f"Step {step:02d} | "
        f"{mode:6s} | "
        f"Scale {scale:.2f} | "
        f"Goal {goal_distance:.4f} | "
        f"Current clr {current_clearance:.4f} | "
        f"Pred clr {predicted_clearance:.4f} | "
        f"Actual clr {dynamic_clearance:.4f} | "
        f"{safety}"
    )


    previous_anatomy_position = (
        anatomy_now.copy()
    )


    # Slow enough to observe.
    time.sleep(
        STEP_DELAY
    )


    # --------------------------------------------------------
    # Success
    # --------------------------------------------------------

    if info["is_success"]:

        print("\n")
        print("=" * 65)
        print(" SUCCESS")
        print("=" * 65)

        print(
            f"Control steps: "
            f"{step + 1}"
        )

        print(
            f"Minimum dynamic clearance: "
            f"{minimum_dynamic_clearance:.4f}"
        )


        if (
            minimum_dynamic_clearance
            < DANGER_RADIUS
        ):

            print(
                "Safety result: "
                "DANGER-ZONE VIOLATION"
            )

        else:

            print(
                "Safety result: "
                "NO DANGER-ZONE VIOLATION"
            )


        print("=" * 65)


        time.sleep(5)

        break


# ============================================================
# CLEANUP
# ============================================================

env.close()
