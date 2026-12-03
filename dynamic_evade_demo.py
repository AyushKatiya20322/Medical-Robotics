import time
import numpy as np
import pybullet as p

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# DYNAMIC RISK-AWARE + HOLD + EVADE DEMO
#
# Diagnostic scenario:
#   amplitude = 0.04
#   trial     = 4
#   task seed = 30003
#   phase     = generated from phase seed 40003
#
# This is the same paired condition in which HOLD previously
# produced minimum clearance 0.0482 < danger radius 0.06.
# ============================================================


# ============================================================
# CONTROL PARAMETERS
# ============================================================

FINE_SCALE = 0.30
COARSE_SCALE = 0.60

# Small defensive movement.
EVADE_SCALE = 0.25

GOAL_FINE_DISTANCE = 0.15


# ============================================================
# ANATOMY PARAMETERS
# ============================================================

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06
RISK_RADIUS = 0.11

MOTION_AMPLITUDE = 0.04
MOTION_PERIOD_STEPS = 24


# ============================================================
# EXACT DIAGNOSTIC CASE
# ============================================================

TASK_SEED = 30003
PHASE_SEED = 40003

phase_rng = np.random.RandomState(
    PHASE_SEED
)

PHASE = phase_rng.uniform(
    0.0,
    2.0 * np.pi
)


# ============================================================
# DEMO SETTINGS
# ============================================================

MAX_STEPS = 100

STEP_DELAY = 0.30

MAX_CONSECUTIVE_HOLD = 20


# ============================================================
# BASIC GEOMETRY
# ============================================================

def normalize(vector):

    norm = np.linalg.norm(vector)

    if norm < 1e-10:
        return np.zeros_like(vector)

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

    if norm < 1e-10:

        return np.array([
            0.0,
            1.0,
            0.0
        ])

    return (
        perpendicular / norm
    )


# ============================================================
# ANATOMY MOTION
# ============================================================

def anatomy_position(
    step,
    center,
    motion_direction
):

    angle = (
        2.0
        * np.pi
        * step
        / MOTION_PERIOD_STEPS
        + PHASE
    )

    displacement = (
        MOTION_AMPLITUDE
        * np.sin(angle)
    )

    return (
        center
        + displacement
        * motion_direction
    )


# ============================================================
# CONTINUOUS RELATIVE-MOTION CLEARANCE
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
# SURROL POSITION PREDICTION
# ============================================================

def predicted_position(
    env,
    current,
    normalized_command,
    scale
):

    return (
        current
        + normalized_command
        * scale
        * 0.01
        * env.SCALING
    )


# ============================================================
# CONVERT DESIRED WORLD DIRECTION TO ACTION
# ============================================================

def action_from_direction(
    direction,
    scale
):

    command = (
        direction / 0.01
    )


    if np.abs(command).max() > 1:

        command /= (
            np.abs(command).max()
        )


    command *= scale


    return np.array([
        command[0],
        command[1],
        command[2],
        0.0,
        0.0
    ])


# ============================================================
# PREDICT POSITION PRODUCED BY EVADE ACTION
# ============================================================

def predict_from_action(
    env,
    current,
    action
):

    return (
        current
        + action[:3]
        * 0.01
        * env.SCALING
    )


# ============================================================
# FOUR-MODE CONTROLLER
# ============================================================

def controller(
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
    # Goal command
    # --------------------------------------------------------

    error = (
        target - current
    )

    goal_distance = np.linalg.norm(
        error
    )


    delta_pos = (
        error / 0.01
    )


    if np.abs(delta_pos).max() > 1:

        delta_pos /= (
            np.abs(delta_pos).max()
        )


    # ========================================================
    # OPTION 1: COARSE TOWARD GOAL
    # ========================================================

    coarse_position = predicted_position(
        env,
        current,
        delta_pos,
        COARSE_SCALE
    )


    coarse_clearance = moving_segment_distance(
        current,
        coarse_position,
        anatomy_now,
        anatomy_next
    )


    # ========================================================
    # OPTION 2: FINE TOWARD GOAL
    # ========================================================

    fine_position = predicted_position(
        env,
        current,
        delta_pos,
        FINE_SCALE
    )


    fine_clearance = moving_segment_distance(
        current,
        fine_position,
        anatomy_now,
        anatomy_next
    )


    # ========================================================
    # OPTION 3: HOLD
    # ========================================================

    hold_position = (
        current.copy()
    )


    hold_clearance = moving_segment_distance(
        current,
        hold_position,
        anatomy_now,
        anatomy_next
    )


    # ========================================================
    # OPTION 4: EVADE
    #
    # Move directly away from predicted anatomy position.
    # ========================================================

    predicted_anatomy = (
        anatomy_next
    )


    evade_direction = normalize(
        current
        - predicted_anatomy
    )


    evade_action = action_from_direction(
        evade_direction,
        EVADE_SCALE
    )


    evade_position = predict_from_action(
        env,
        current,
        evade_action
    )


    evade_clearance = moving_segment_distance(
        current,
        evade_position,
        anatomy_now,
        anatomy_next
    )


    current_clearance = np.linalg.norm(
        current
        - anatomy_now
    )


    # ========================================================
    # DECISION LOGIC
    # ========================================================

    # --------------------------------------------------------
    # If close to goal, FINE is preferred only if safe.
    # --------------------------------------------------------

    if (
        goal_distance
        < GOAL_FINE_DISTANCE
        and fine_clearance
        >= DANGER_RADIUS
    ):

        mode = "FINE"

        action = action_from_direction(
            error,
            FINE_SCALE
        )


    # --------------------------------------------------------
    # Safe enough for COARSE movement.
    # --------------------------------------------------------

    elif (
        coarse_clearance
        >= RISK_RADIUS
        and current_clearance
        >= RISK_RADIUS
    ):

        mode = "COARSE"

        action = action_from_direction(
            error,
            COARSE_SCALE
        )


    # --------------------------------------------------------
    # Coarse is risky, but FINE remains outside danger.
    # --------------------------------------------------------

    elif (
        fine_clearance
        >= DANGER_RADIUS
    ):

        mode = "FINE"

        action = action_from_direction(
            error,
            FINE_SCALE
        )


    # --------------------------------------------------------
    # Forward motion is unsafe.
    # If holding is safe, wait.
    # --------------------------------------------------------

    elif (
        hold_clearance
        >= DANGER_RADIUS
    ):

        mode = "HOLD"

        action = np.array([
            0.0,
            0.0,
            0.0,
            0.0,
            0.0
        ])


    # --------------------------------------------------------
    # Forward motion and HOLD are both unsafe.
    #
    # Try spatial escape.
    # --------------------------------------------------------

    else:

        mode = "EVADE"

        action = evade_action


    return {
        "action":
            action,

        "mode":
            mode,

        "goal_distance":
            goal_distance,

        "current_clearance":
            current_clearance,

        "coarse_clearance":
            coarse_clearance,

        "fine_clearance":
            fine_clearance,

        "hold_clearance":
            hold_clearance,

        "evade_clearance":
            evade_clearance,

        "coarse_position":
            coarse_position,

        "fine_position":
            fine_position,

        "evade_position":
            evade_position
    }


# ============================================================
# VISUAL ANATOMY
# ============================================================

def create_anatomy(
    initial_position
):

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
        baseVisualShapeIndex=
            risk_visual,
        basePosition=
            initial_position.tolist()
    )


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
        baseVisualShapeIndex=
            danger_visual,
        basePosition=
            initial_position.tolist()
    )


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
        baseVisualShapeIndex=
            anatomy_visual,
        basePosition=
            initial_position.tolist()
    )


    return (
        anatomy_body,
        danger_body,
        risk_body
    )


def move_anatomy(
    bodies,
    position
):

    orientation = [
        0,
        0,
        0,
        1
    ]


    for body in bodies:

        p.resetBasePositionAndOrientation(
            body,
            position.tolist(),
            orientation
        )


# ============================================================
# START SURROL
# ============================================================

print("\n")
print("=" * 78)
print(" DYNAMIC COARSE / FINE / HOLD / EVADE DEMO")
print("=" * 78)

print(
    f"Task seed:        {TASK_SEED}"
)

print(
    f"Phase seed:       {PHASE_SEED}"
)

print(
    f"Phase:            {PHASE:.6f}"
)

print(
    f"Motion amplitude: {MOTION_AMPLITUDE}"
)

print(
    f"Motion period:    {MOTION_PERIOD_STEPS}"
)

print(
    f"Danger radius:    {DANGER_RADIUS}"
)

print(
    f"Risk radius:      {RISK_RADIUS}"
)

print(
    f"Evade scale:      {EVADE_SCALE}"
)

print("=" * 78)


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
# BUILD ANATOMY TRAJECTORY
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


motion_direction = (
    -perpendicular
)


initial_anatomy = anatomy_position(
    0,
    anatomy_center,
    motion_direction
)


bodies = create_anatomy(
    initial_anatomy
)


# ============================================================
# LABELS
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


time.sleep(3)


# ============================================================
# METRICS
# ============================================================

minimum_clearance = float(
    "inf"
)

previous_mode = None

violation = False

coarse_steps = 0
fine_steps = 0
hold_steps = 0
evade_steps = 0

path_length = 0.0


# ============================================================
# CONTROL LOOP
# ============================================================

for step in range(MAX_STEPS):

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


    move_anatomy(
        bodies,
        anatomy_now
    )


    decision = controller(
        env,
        obs,
        anatomy_now,
        anatomy_next
    )


    mode = decision[
        "mode"
    ]


    if mode == "COARSE":
        coarse_steps += 1

    elif mode == "FINE":
        fine_steps += 1

    elif mode == "HOLD":
        hold_steps += 1

    elif mode == "EVADE":
        evade_steps += 1


    if mode != previous_mode:

        print(
            "\n>>> SWITCHED TO "
            f"{mode} MODE "
            f"at step {step}"
        )

        previous_mode = mode


    robot_before = (
        obs["achieved_goal"].copy()
    )


    obs, reward, done, info = env.step(
        decision["action"]
    )


    robot_after = (
        obs["achieved_goal"].copy()
    )


    path_length += np.linalg.norm(
        robot_after
        - robot_before
    )


    actual_clearance = moving_segment_distance(
        robot_before,
        robot_after,
        anatomy_now,
        anatomy_next
    )


    minimum_clearance = min(
        minimum_clearance,
        actual_clearance
    )


    if (
        actual_clearance
        < DANGER_RADIUS
    ):

        violation = True


    # ========================================================
    # TRAJECTORY COLOR
    # ========================================================

    if mode == "COARSE":

        color = [
            1.0,
            0.55,
            0.0
        ]

    elif mode == "FINE":

        color = [
            0.0,
            0.9,
            0.2
        ]

    elif mode == "HOLD":

        color = [
            0.7,
            0.0,
            0.8
        ]

    else:

        # EVADE
        color = [
            0.0,
            0.8,
            1.0
        ]


    p.addUserDebugLine(
        robot_before.tolist(),
        robot_after.tolist(),
        lineColorRGB=color,
        lineWidth=5,
        lifeTime=0
    )


    # Predicted anatomy motion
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


    # Predicted evade movement
    p.addUserDebugLine(
        robot_before.tolist(),
        decision[
            "evade_position"
        ].tolist(),
        lineColorRGB=[
            0.0,
            0.8,
            1.0
        ],
        lineWidth=2,
        lifeTime=0.5
    )


    if (
        actual_clearance
        < DANGER_RADIUS
    ):

        safety = "DANGER"

    elif (
        actual_clearance
        < RISK_RADIUS
    ):

        safety = "RISK"

    else:

        safety = "SAFE"


    print(
        f"Step {step:02d} | "
        f"{mode:6s} | "
        f"Goal {decision['goal_distance']:.4f} | "
        f"Current {decision['current_clearance']:.4f} | "
        f"C {decision['coarse_clearance']:.4f} | "
        f"F {decision['fine_clearance']:.4f} | "
        f"H {decision['hold_clearance']:.4f} | "
        f"E {decision['evade_clearance']:.4f} | "
        f"Actual {actual_clearance:.4f} | "
        f"{safety}"
    )


    time.sleep(
        STEP_DELAY
    )


    if info["is_success"]:

        final_error = np.linalg.norm(
            obs["desired_goal"]
            - obs["achieved_goal"]
        )


        print("\n")
        print("=" * 78)
        print(" SUCCESS")
        print("=" * 78)

        print(
            f"Total cycles:              "
            f"{step + 1}"
        )

        print(
            f"Coarse steps:              "
            f"{coarse_steps}"
        )

        print(
            f"Fine steps:                "
            f"{fine_steps}"
        )

        print(
            f"HOLD cycles:               "
            f"{hold_steps}"
        )

        print(
            f"EVADE steps:               "
            f"{evade_steps}"
        )

        print(
            f"Minimum dynamic clearance: "
            f"{minimum_clearance:.4f}"
        )

        print(
            f"Path length:               "
            f"{path_length:.4f}"
        )

        print(
            f"Final error:               "
            f"{final_error:.4f}"
        )


        if violation:

            print(
                "Safety result:             "
                "DANGER-ZONE VIOLATION"
            )

        else:

            print(
                "Safety result:             "
                "NO DANGER-ZONE VIOLATION"
            )


        print("=" * 78)

        time.sleep(5)

        break


else:

    print("\n")
    print("=" * 78)
    print(" FAILED TO REACH TARGET")
    print("=" * 78)

    print(
        f"Minimum dynamic clearance: "
        f"{minimum_clearance:.4f}"
    )

    print(
        f"EVADE steps: "
        f"{evade_steps}"
    )

    print("=" * 78)


env.close()
