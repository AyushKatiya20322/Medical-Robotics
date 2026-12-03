import os
import time
import subprocess
import numpy as np
import pybullet as p

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# FINAL PRESENTATION VIDEO
# Held-out dynamic-anatomy Trial 6
# ============================================================

TASK_SEED = 50005
PHASE_SEED = 60005

MOTION_AMPLITUDE = 0.04
MOTION_PERIOD_STEPS = 24

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06
RISK_RADIUS = 0.11

FINE_SCALE = 0.30
COARSE_SCALE = 0.60
EVADE_SCALE = 0.25

GOAL_FINE_DISTANCE = 0.15

MAX_STEPS = 100

# Slow enough to see controller behavior clearly.
STEP_DELAY = 0.30

# Extra pause at beginning/end.
START_PAUSE = 2.0
END_PAUSE = 3.0

OUTPUT_DIR = "project/final_videos"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


CONTROLLERS = [
    "uniform",
    "risk",
    "hold",
    "evade"
]


DISPLAY_NAMES = {
    "uniform":
        "Uniform Fine",

    "risk":
        "Risk-Aware",

    "hold":
        "Risk + HOLD",

    "evade":
        "Risk + HOLD + EVADE"
}


# ============================================================
# GEOMETRY
# ============================================================

def normalize(v):

    n = np.linalg.norm(v)

    if n < 1e-10:
        return np.zeros_like(v)

    return v / n


def make_perpendicular(direction):

    perpendicular = np.array([
        -direction[1],
        direction[0],
        0.0
    ])

    n = np.linalg.norm(
        perpendicular
    )

    if n < 1e-10:

        return np.array([
            0.0,
            1.0,
            0.0
        ])

    return perpendicular / n


# ============================================================
# DYNAMIC ANATOMY
# ============================================================

phase_rng = np.random.RandomState(
    PHASE_SEED
)

PHASE = phase_rng.uniform(
    0.0,
    2.0 * np.pi
)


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
# CONTINUOUS CLEARANCE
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

    lam = (
        -np.dot(
            relative_start,
            relative_velocity
        )
        / denominator
    )

    lam = np.clip(
        lam,
        0.0,
        1.0
    )

    closest = (
        relative_start
        + lam
        * relative_velocity
    )

    return np.linalg.norm(
        closest
    )


# ============================================================
# ACTION HELPERS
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


def predicted_position(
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
# CONTROLLER
# ============================================================

def get_decision(
    env,
    obs,
    controller,
    anatomy_now,
    anatomy_next
):

    current = (
        obs["achieved_goal"].copy()
    )

    target = (
        obs["desired_goal"].copy()
    )

    error = (
        target - current
    )

    goal_distance = np.linalg.norm(
        error
    )


    coarse_action = (
        action_from_direction(
            error,
            COARSE_SCALE
        )
    )

    fine_action = (
        action_from_direction(
            error,
            FINE_SCALE
        )
    )


    coarse_position = (
        predicted_position(
            env,
            current,
            coarse_action
        )
    )

    fine_position = (
        predicted_position(
            env,
            current,
            fine_action
        )
    )


    coarse_clearance = (
        moving_segment_distance(
            current,
            coarse_position,
            anatomy_now,
            anatomy_next
        )
    )

    fine_clearance = (
        moving_segment_distance(
            current,
            fine_position,
            anatomy_now,
            anatomy_next
        )
    )

    hold_clearance = (
        moving_segment_distance(
            current,
            current,
            anatomy_now,
            anatomy_next
        )
    )


    current_clearance = np.linalg.norm(
        current
        - anatomy_now
    )


    evade_direction = normalize(
        current
        - anatomy_next
    )

    evade_action = (
        action_from_direction(
            evade_direction,
            EVADE_SCALE
        )
    )

    evade_position = (
        predicted_position(
            env,
            current,
            evade_action
        )
    )

    evade_clearance = (
        moving_segment_distance(
            current,
            evade_position,
            anatomy_now,
            anatomy_next
        )
    )


    # ========================================================
    # UNIFORM
    # ========================================================

    if controller == "uniform":

        mode = "FINE"
        action = fine_action


    # ========================================================
    # RISK
    # ========================================================

    elif controller == "risk":

        if (
            coarse_clearance
            < RISK_RADIUS

            or current_clearance
            < RISK_RADIUS

            or goal_distance
            < GOAL_FINE_DISTANCE
        ):

            mode = "FINE"
            action = fine_action

        else:

            mode = "COARSE"
            action = coarse_action


    # ========================================================
    # HOLD
    # ========================================================

    elif controller == "hold":

        if (
            fine_clearance
            < DANGER_RADIUS
        ):

            mode = "HOLD"

            action = np.zeros(
                5
            )

        elif (
            coarse_clearance
            < RISK_RADIUS

            or current_clearance
            < RISK_RADIUS

            or goal_distance
            < GOAL_FINE_DISTANCE
        ):

            mode = "FINE"
            action = fine_action

        else:

            mode = "COARSE"
            action = coarse_action


    # ========================================================
    # EVADE
    # ========================================================

    elif controller == "evade":

        if (
            coarse_clearance
            >= RISK_RADIUS

            and current_clearance
            >= RISK_RADIUS

            and goal_distance
            >= GOAL_FINE_DISTANCE
        ):

            mode = "COARSE"
            action = coarse_action

        elif (
            fine_clearance
            >= DANGER_RADIUS
        ):

            mode = "FINE"
            action = fine_action

        elif (
            hold_clearance
            >= DANGER_RADIUS
        ):

            mode = "HOLD"

            action = np.zeros(
                5
            )

        else:

            mode = "EVADE"
            action = evade_action


    else:

        raise ValueError(
            controller
        )


    return {
        "mode":
            mode,

        "action":
            action,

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
            evade_clearance
    }


# ============================================================
# CREATE MOVING ANATOMY VISUALIZATION
# ============================================================

def create_anatomy_visuals(
    initial_position
):

    # --------------------------------------------------------
    # Outer risk region
    # --------------------------------------------------------

    risk_visual = (
        p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=RISK_RADIUS,
            rgbaColor=[
                1.0,
                0.65,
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
    # Danger region
    # --------------------------------------------------------

    danger_visual = (
        p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=DANGER_RADIUS,
            rgbaColor=[
                1.0,
                0.0,
                0.0,
                0.20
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
    # Critical anatomy center
    # --------------------------------------------------------

    center_visual = (
        p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=0.020,
            rgbaColor=[
                0.8,
                0.0,
                0.0,
                1.0
            ]
        )
    )

    center_body = (
        p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=
                center_visual,
            basePosition=
                initial_position.tolist()
        )
    )


    return [
        risk_body,
        danger_body,
        center_body
    ]


def update_anatomy_visuals(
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
# MODE COLORS
# ============================================================

MODE_COLORS = {
    "COARSE": [
        1.0,
        0.55,
        0.0
    ],

    "FINE": [
        0.0,
        0.8,
        0.2
    ],

    "HOLD": [
        0.7,
        0.0,
        0.8
    ],

    "EVADE": [
        0.0,
        0.7,
        1.0
    ]
}


# ============================================================
# RUN ONE PRESENTATION DEMO
# ============================================================

def run_demo(
    controller
):

    print("\n")
    print("=" * 78)

    print(
        DISPLAY_NAMES[
            controller
        ]
    )

    print("=" * 78)


    # --------------------------------------------------------
    # SurRoL GUI
    # --------------------------------------------------------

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


    trajectory = (
        target - start
    )

    trajectory_direction = (
        normalize(
            trajectory
        )
    )

    midpoint = (
        start + target
    ) / 2.0

    perpendicular = (
        make_perpendicular(
            trajectory_direction
        )
    )

    anatomy_center = (
        midpoint
        + perpendicular
        * VESSEL_OFFSET
    )

    motion_direction = (
        -perpendicular
    )


    initial_anatomy = (
        anatomy_position(
            0,
            anatomy_center,
            motion_direction
        )
    )


    anatomy_bodies = (
        create_anatomy_visuals(
            initial_anatomy
        )
    )


    # --------------------------------------------------------
    # Camera
    # --------------------------------------------------------

    p.resetDebugVisualizerCamera(
        cameraDistance=1.0,
        cameraYaw=35,
        cameraPitch=-35,
        cameraTargetPosition=
            midpoint.tolist()
    )


    # --------------------------------------------------------
    # Persistent labels
    # --------------------------------------------------------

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


    p.addUserDebugText(
        DISPLAY_NAMES[
            controller
        ],
        (
            midpoint
            + np.array([
                0.0,
                0.0,
                0.25
            ])
        ).tolist(),
        textColorRGB=[
            1.0,
            1.0,
            1.0
        ],
        textSize=1.6
    )


    time.sleep(
        START_PAUSE
    )


    minimum_clearance = float(
        "inf"
    )

    violation = False

    previous_mode = None

    coarse_steps = 0
    fine_steps = 0
    hold_steps = 0
    evade_steps = 0


    # ========================================================
    # CONTROL LOOP
    # ========================================================

    for step in range(
        MAX_STEPS
    ):

        anatomy_now = (
            anatomy_position(
                step,
                anatomy_center,
                motion_direction
            )
        )

        anatomy_next = (
            anatomy_position(
                step + 1,
                anatomy_center,
                motion_direction
            )
        )


        update_anatomy_visuals(
            anatomy_bodies,
            anatomy_now
        )


        decision = (
            get_decision(
                env,
                obs,
                controller,
                anatomy_now,
                anatomy_next
            )
        )


        mode = (
            decision[
                "mode"
            ]
        )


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
                f"\n>>> "
                f"{DISPLAY_NAMES[controller]} "
                f"SWITCHED TO "
                f"{mode} "
                f"at step {step}"
            )

            previous_mode = mode


        robot_before = (
            obs[
                "achieved_goal"
            ].copy()
        )


        obs, reward, done, info = (
            env.step(
                decision[
                    "action"
                ]
            )
        )


        robot_after = (
            obs[
                "achieved_goal"
            ].copy()
        )


        actual_clearance = (
            moving_segment_distance(
                robot_before,
                robot_after,
                anatomy_now,
                anatomy_next
            )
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


        # ----------------------------------------------------
        # Trajectory
        # ----------------------------------------------------

        color = (
            MODE_COLORS[
                mode
            ]
        )


        p.addUserDebugLine(
            robot_before.tolist(),
            robot_after.tolist(),
            lineColorRGB=color,
            lineWidth=5,
            lifeTime=0
        )


        # ----------------------------------------------------
        # Anatomy motion direction
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Dynamic HUD
        # ----------------------------------------------------

        hud_position = (
            midpoint
            + np.array([
                -0.20,
                0.0,
                0.20
            ])
        )


        if (
            actual_clearance
            < DANGER_RADIUS
        ):

            safety_text = (
                "DANGER"
            )

            safety_color = [
                1.0,
                0.0,
                0.0
            ]

        elif (
            actual_clearance
            < RISK_RADIUS
        ):

            safety_text = (
                "RISK"
            )

            safety_color = [
                1.0,
                0.6,
                0.0
            ]

        else:

            safety_text = (
                "SAFE"
            )

            safety_color = [
                0.0,
                1.0,
                0.0
            ]


        hud = (
            f"MODE: {mode}\n"
            f"Goal distance: "
            f"{decision['goal_distance']:.3f}\n"
            f"Clearance: "
            f"{actual_clearance:.3f}\n"
            f"Threshold: "
            f"{DANGER_RADIUS:.3f}\n"
            f"{safety_text}"
        )


        p.addUserDebugText(
            hud,
            hud_position.tolist(),
            textColorRGB=
                safety_color,
            textSize=1.1,
            lifeTime=
                STEP_DELAY * 1.3
        )


        print(
            f"Step {step:02d} | "
            f"{mode:6s} | "
            f"Goal "
            f"{decision['goal_distance']:.4f} | "
            f"Clr "
            f"{actual_clearance:.4f} | "
            f"{safety_text}"
        )


        time.sleep(
            STEP_DELAY
        )


        if info[
            "is_success"
        ]:

            break


    # ========================================================
    # FINAL RESULT
    # ========================================================

    if violation:

        final_text = (
            "TASK COMPLETE\n"
            "DANGER-ZONE VIOLATION"
        )

        final_color = [
            1.0,
            0.0,
            0.0
        ]

    else:

        final_text = (
            "TASK COMPLETE\n"
            "NO DANGER-ZONE VIOLATION"
        )

        final_color = [
            0.0,
            1.0,
            0.0
        ]


    p.addUserDebugText(
        final_text,
        (
            midpoint
            + np.array([
                0.0,
                0.0,
                0.18
            ])
        ).tolist(),
        textColorRGB=
            final_color,
        textSize=1.5,
        lifeTime=
            END_PAUSE
    )


    print("\n")
    print("-" * 78)

    print(
        f"Controller: "
        f"{DISPLAY_NAMES[controller]}"
    )

    print(
        f"Minimum clearance: "
        f"{minimum_clearance:.4f}"
    )

    print(
        f"Violation: "
        f"{violation}"
    )

    print(
        f"COARSE: "
        f"{coarse_steps}"
    )

    print(
        f"FINE: "
        f"{fine_steps}"
    )

    print(
        f"HOLD: "
        f"{hold_steps}"
    )

    print(
        f"EVADE: "
        f"{evade_steps}"
    )

    print("-" * 78)


    time.sleep(
        END_PAUSE
    )


    env.close()


# ============================================================
# MAIN
# ============================================================

print("\n")
print("=" * 78)
print(" FINAL SURROL PRESENTATION DEMOS")
print("=" * 78)

print(
    f"Held-out trial: 6"
)

print(
    f"Task seed: "
    f"{TASK_SEED}"
)

print(
    f"Phase seed: "
    f"{PHASE_SEED}"
)

print(
    f"Phase: "
    f"{PHASE:.6f}"
)

print(
    f"Motion amplitude: "
    f"{MOTION_AMPLITUDE}"
)

print(
    f"Danger threshold: "
    f"{DANGER_RADIUS}"
)

print("=" * 78)


for controller in CONTROLLERS:

    input(
        "\nPress ENTER to launch "
        + DISPLAY_NAMES[
            controller
        ]
        + "..."
    )

    run_demo(
        controller
    )


print("\n")
print("=" * 78)
print(" ALL DEMOS COMPLETE")
print("=" * 78)
