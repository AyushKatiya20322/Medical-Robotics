import time
import numpy as np
import pybullet as p

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# DYNAMIC RISK-AWARE + HOLD DEMO
# ============================================================

# ------------------------------------------------------------
# CONTROL SETTINGS
# ------------------------------------------------------------

FINE_SCALE = 0.30
COARSE_SCALE = 0.60

GOAL_FINE_DISTANCE = 0.15


# ------------------------------------------------------------
# DYNAMIC ANATOMY SETTINGS
# ------------------------------------------------------------

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06
RISK_RADIUS = 0.11

MOTION_AMPLITUDE = 0.04

MOTION_PERIOD_STEPS = 24


# ------------------------------------------------------------
# DEMO SETTINGS
# ------------------------------------------------------------

MAX_STEPS = 100

STEP_DELAY = 0.30

TASK_SEED = 1000

# Prevent pathological infinite waiting.
MAX_CONSECUTIVE_HOLD_STEPS = 20


# ============================================================
# GEOMETRY
# ============================================================

def normalize(vector):

    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        return vector

    return vector / norm


def make_perpendicular(direction):

    perpendicular = np.array([
        -direction[1],
        direction[0],
        0.0
    ])

    norm = np.linalg.norm(
        perpendicular
    )

    if norm < 1e-8:

        return np.array([
            0.0,
            1.0,
            0.0
        ])

    return perpendicular / norm


# ============================================================
# DYNAMIC ANATOMY
# ============================================================

def anatomy_position(
    step,
    center,
    motion_direction
):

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

    return (
        center
        + displacement
        * motion_direction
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
# PREDICT ROBOT POSITION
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

def dynamic_controller(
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
    # Goal information
    # --------------------------------------------------------

    error = (
        target - current
    )

    goal_distance = np.linalg.norm(
        error
    )


    # --------------------------------------------------------
    # Nominal movement direction
    # --------------------------------------------------------

    delta_pos = (
        error / 0.01
    )


    if np.abs(delta_pos).max() > 1:

        delta_pos /= (
            np.abs(delta_pos).max()
        )


    # --------------------------------------------------------
    # Predict COARSE movement
    # --------------------------------------------------------

    predicted_coarse_position = (
        predicted_robot_position(
            env,
            current,
            delta_pos,
            COARSE_SCALE
        )
    )


    predicted_coarse_clearance = (
        moving_segment_distance(
            current,
            predicted_coarse_position,
            anatomy_now,
            anatomy_next
        )
    )


    # --------------------------------------------------------
    # Predict FINE movement
    # --------------------------------------------------------

    predicted_fine_position = (
        predicted_robot_position(
            env,
            current,
            delta_pos,
            FINE_SCALE
        )
    )


    predicted_fine_clearance = (
        moving_segment_distance(
            current,
            predicted_fine_position,
            anatomy_now,
            anatomy_next
        )
    )


    # --------------------------------------------------------
    # Predict HOLD
    #
    # Robot remains stationary, anatomy continues moving.
    # --------------------------------------------------------

    predicted_hold_clearance = (
        moving_segment_distance(
            current,
            current,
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


    # ========================================================
    # DECISION TREE
    # ========================================================

    # --------------------------------------------------------
    # CASE 1:
    # Even a FINE movement would enter the danger zone.
    #
    # HOLD if remaining stationary is safer.
    # --------------------------------------------------------

    if (
        predicted_fine_clearance
        < DANGER_RADIUS
    ):

        # If HOLD itself is also unsafe, we still HOLD because
        # this controller does not yet have detour/replanning.
        #
        # We will report this explicitly.
        mode = "HOLD"

        scale = 0.0


    # --------------------------------------------------------
    # CASE 2:
    # Coarse movement approaches the warning region.
    # --------------------------------------------------------

    elif (
        predicted_coarse_clearance
        < RISK_RADIUS

        or current_clearance
        < RISK_RADIUS

        or goal_distance
        < GOAL_FINE_DISTANCE
    ):

        mode = "FINE"

        scale = FINE_SCALE


    # --------------------------------------------------------
    # CASE 3:
    # Safe region.
    # --------------------------------------------------------

    else:

        mode = "COARSE"

        scale = COARSE_SCALE


    # --------------------------------------------------------
    # Construct action
    # --------------------------------------------------------

    if mode == "HOLD":

        action = np.array([
            0.0,
            0.0,
            0.0,
            0.0,
            0.0
        ])

    else:

        delta_pos *= scale

        action = np.array([
            delta_pos[0],
            delta_pos[1],
            delta_pos[2],
            0.0,
            0.0
        ])


    return {
        "action":
            action,

        "mode":
            mode,

        "scale":
            scale,

        "goal_distance":
            goal_distance,

        "current_clearance":
            current_clearance,

        "coarse_clearance":
            predicted_coarse_clearance,

        "fine_clearance":
            predicted_fine_clearance,

        "hold_clearance":
            predicted_hold_clearance,

        "coarse_position":
            predicted_coarse_position,

        "fine_position":
            predicted_fine_position
    }


# ============================================================
# CREATE DYNAMIC ANATOMY VISUALS
# ============================================================

def create_dynamic_anatomy(
    initial_position
):

    # Warning region
    risk_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=RISK_RADIUS,
        rgbaColor=[
            1.0,
            0.55,
            0.0,
            0.10
        ]
    )


    risk_body = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=risk_visual,
        basePosition=initial_position.tolist()
    )


    # Danger region
    danger_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=DANGER_RADIUS,
        rgbaColor=[
            1.0,
            0.0,
            0.0,
            0.20
        ]
    )


    danger_body = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=danger_visual,
        basePosition=initial_position.tolist()
    )


    # Critical anatomy center
    anatomy_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=0.025,
        rgbaColor=[
            0.85,
            0.0,
            0.0,
            1.0
        ]
    )


    anatomy_body = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=anatomy_visual,
        basePosition=initial_position.tolist()
    )


    return (
        anatomy_body,
        danger_body,
        risk_body
    )


# ============================================================
# MOVE ANATOMY VISUALS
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


    for body in [
        anatomy_body,
        danger_body,
        risk_body
    ]:

        p.resetBasePositionAndOrientation(
            body,
            position.tolist(),
            orientation
        )


# ============================================================
# START ENVIRONMENT
# ============================================================

print("\n")
print("=" * 72)
print(" DYNAMIC RISK-AWARE + HOLD DEMO")
print("=" * 72)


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
# ANATOMY GEOMETRY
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


perpendicular = make_perpendicular(
    trajectory_direction
)


anatomy_center = (
    midpoint
    + perpendicular
    * VESSEL_OFFSET
)


# Anatomy moves toward and away from nominal trajectory.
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
# CREATE VISUALS
# ============================================================

(
    anatomy_body,
    danger_body,
    risk_body
) = create_dynamic_anatomy(
    initial_anatomy_position
)


# Labels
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
# PARAMETERS
# ============================================================

print(
    "Start:",
    np.round(start, 4)
)

print(
    "Target:",
    np.round(target, 4)
)

print(
    "Anatomy center:",
    np.round(
        anatomy_center,
        4
    )
)


print("\nDynamic anatomy")

print(
    f"Nominal offset:          "
    f"{VESSEL_OFFSET}"
)

print(
    f"Motion amplitude:        "
    f"{MOTION_AMPLITUDE}"
)

print(
    f"Motion period:           "
    f"{MOTION_PERIOD_STEPS} steps"
)

print(
    f"Danger radius:           "
    f"{DANGER_RADIUS}"
)

print(
    f"Risk radius:             "
    f"{RISK_RADIUS}"
)


print("\nController")

print(
    f"Coarse scale:            "
    f"{COARSE_SCALE}"
)

print(
    f"Fine scale:              "
    f"{FINE_SCALE}"
)

print(
    f"Goal fine distance:      "
    f"{GOAL_FINE_DISTANCE}"
)

print("=" * 72)


time.sleep(3)


# ============================================================
# RUN
# ============================================================

minimum_dynamic_clearance = float(
    "inf"
)

previous_mode = None

consecutive_hold_steps = 0

total_hold_steps = 0

fine_steps = 0

coarse_steps = 0

violation_occurred = False


for step in range(MAX_STEPS):

    # --------------------------------------------------------
    # Anatomy positions
    # --------------------------------------------------------

    anatomy_now = anatomy_position(
        step,
        anatomy_center,
        motion_direction
    )


    anatomy_next = anatomy_position(
        step + 1,
        anatomy_center,
        motion_direction
    )


    move_anatomy_visuals(
        anatomy_body,
        danger_body,
        risk_body,
        anatomy_now
    )


    # --------------------------------------------------------
    # Controller decision
    # --------------------------------------------------------

    decision = dynamic_controller(
        env,
        obs,
        anatomy_now,
        anatomy_next
    )


    action = (
        decision["action"]
    )

    mode = (
        decision["mode"]
    )


    # --------------------------------------------------------
    # Mode counters
    # --------------------------------------------------------

    if mode == "HOLD":

        consecutive_hold_steps += 1
        total_hold_steps += 1

    else:

        consecutive_hold_steps = 0


    if mode == "FINE":

        fine_steps += 1


    if mode == "COARSE":

        coarse_steps += 1


    # --------------------------------------------------------
    # Mode switch message
    # --------------------------------------------------------

    if mode != previous_mode:

        print(
            "\n>>> SWITCHED TO "
            f"{mode} MODE "
            f"at step {step}"
        )

        previous_mode = mode


    # --------------------------------------------------------
    # Safety check for excessive HOLD
    # --------------------------------------------------------

    if (
        consecutive_hold_steps
        > MAX_CONSECUTIVE_HOLD_STEPS
    ):

        print("\n")
        print("=" * 72)
        print(" ABORTED")
        print("=" * 72)

        print(
            "Maximum consecutive HOLD duration exceeded."
        )

        print(
            "This scenario requires spatial replanning, "
            "not only temporal waiting."
        )

        print("=" * 72)

        break


    # --------------------------------------------------------
    # Robot before action
    # --------------------------------------------------------

    robot_before = (
        obs["achieved_goal"].copy()
    )


    # --------------------------------------------------------
    # Execute
    # --------------------------------------------------------

    obs, reward, done, info = (
        env.step(action)
    )


    robot_after = (
        obs["achieved_goal"].copy()
    )


    # --------------------------------------------------------
    # Actual dynamic clearance
    # --------------------------------------------------------

    actual_clearance = (
        moving_segment_distance(
            robot_before,
            robot_after,
            anatomy_now,
            anatomy_next
        )
    )


    minimum_dynamic_clearance = min(
        minimum_dynamic_clearance,
        actual_clearance
    )


    if (
        actual_clearance
        < DANGER_RADIUS
    ):

        violation_occurred = True


    # --------------------------------------------------------
    # Draw executed robot motion
    # --------------------------------------------------------

    if mode == "COARSE":

        line_color = [
            1.0,
            0.55,
            0.0
        ]

    elif mode == "FINE":

        line_color = [
            0.0,
            0.9,
            0.2
        ]

    else:

        line_color = [
            0.8,
            0.1,
            0.8
        ]


    p.addUserDebugLine(
        robot_before.tolist(),
        robot_after.tolist(),
        lineColorRGB=line_color,
        lineWidth=5,
        lifeTime=0
    )


    # --------------------------------------------------------
    # Draw predicted coarse movement
    # --------------------------------------------------------

    p.addUserDebugLine(
        robot_before.tolist(),
        decision[
            "coarse_position"
        ].tolist(),
        lineColorRGB=[
            0.2,
            0.5,
            1.0
        ],
        lineWidth=2,
        lifeTime=0.5
    )


    # --------------------------------------------------------
    # Draw predicted fine movement
    # --------------------------------------------------------

    p.addUserDebugLine(
        robot_before.tolist(),
        decision[
            "fine_position"
        ].tolist(),
        lineColorRGB=[
            0.0,
            1.0,
            0.4
        ],
        lineWidth=2,
        lifeTime=0.5
    )


    # --------------------------------------------------------
    # Draw anatomy movement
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
        lifeTime=0.5
    )


    # --------------------------------------------------------
    # Status
    # --------------------------------------------------------

    if actual_clearance < DANGER_RADIUS:

        safety = "DANGER"

    elif actual_clearance < RISK_RADIUS:

        safety = "RISK"

    else:

        safety = "SAFE"


    print(
        f"Step {step:02d} | "
        f"{mode:6s} | "
        f"Goal {decision['goal_distance']:.4f} | "
        f"Current {decision['current_clearance']:.4f} | "
        f"CoarsePred {decision['coarse_clearance']:.4f} | "
        f"FinePred {decision['fine_clearance']:.4f} | "
        f"HoldPred {decision['hold_clearance']:.4f} | "
        f"Actual {actual_clearance:.4f} | "
        f"{safety}"
    )


    time.sleep(
        STEP_DELAY
    )


    # --------------------------------------------------------
    # Success
    # --------------------------------------------------------

    if info["is_success"]:

        print("\n")
        print("=" * 72)
        print(" SUCCESS")
        print("=" * 72)

        print(
            f"Total control cycles:     "
            f"{step + 1}"
        )

        print(
            f"Coarse movement steps:    "
            f"{coarse_steps}"
        )

        print(
            f"Fine movement steps:      "
            f"{fine_steps}"
        )

        print(
            f"HOLD cycles:              "
            f"{total_hold_steps}"
        )

        print(
            f"Minimum dynamic clearance:"
            f" {minimum_dynamic_clearance:.4f}"
        )


        if violation_occurred:

            print(
                "Safety result:            "
                "DANGER-ZONE VIOLATION"
            )

        else:

            print(
                "Safety result:            "
                "NO DANGER-ZONE VIOLATION"
            )


        print("=" * 72)

        time.sleep(5)

        break


# ============================================================
# CLEANUP
# ============================================================

env.close()
