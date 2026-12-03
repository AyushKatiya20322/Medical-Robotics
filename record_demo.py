import os
import time
import numpy as np
import imageio
import pybullet as p

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# PRESENTATION DEMO SETTINGS
# ============================================================

OUTPUT_DIR = "project/videos"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

CONTROLLERS = [
    "uniform",
    "goal",
    "risk"
]

LABELS = {
    "uniform": "Uniform Fine",
    "goal": "Goal-Aware",
    "risk": "Predictive Risk-Aware"
}


# Use one fixed task so all three videos show
# exactly the same geometry.
TASK_SEED = 10012


# ============================================================
# CONTROL PARAMETERS
# ============================================================

FINE_SCALE = 0.30
COARSE_SCALE = 0.60

GOAL_FINE_DISTANCE = 0.15


# ============================================================
# CRITICAL ANATOMY
# ============================================================

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06

RISK_RADIUS = 0.11


# ============================================================
# VIDEO SETTINGS
# ============================================================

FPS = 10

# Repeat every simulator frame this many times.
# This makes the motion easier to see in a presentation.
FRAME_REPEAT = 5

# Camera resolution
WIDTH = 960
HEIGHT = 720


# ============================================================
# GEOMETRY
# ============================================================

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

    return (
        perpendicular / norm
    )


def create_vessel(start, target):

    trajectory = (
        target - start
    )

    direction = (
        trajectory
        / np.linalg.norm(trajectory)
    )

    midpoint = (
        start + target
    ) / 2.0

    perpendicular = (
        make_perpendicular(
            direction
        )
    )

    return (
        midpoint
        + perpendicular
        * VESSEL_OFFSET
    )


# ============================================================
# SEGMENT CLEARANCE
# ============================================================

def segment_point_distance(
    a,
    b,
    point
):

    ab = (
        b - a
    )

    denominator = np.dot(
        ab,
        ab
    )

    if denominator < 1e-12:

        return np.linalg.norm(
            point - a
        )

    t = (
        np.dot(
            point - a,
            ab
        )
        / denominator
    )

    t = np.clip(
        t,
        0.0,
        1.0
    )

    closest = (
        a + t * ab
    )

    return np.linalg.norm(
        point - closest
    )


# ============================================================
# CONTROLLER
# ============================================================

def make_action(
    env,
    obs,
    controller,
    vessel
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

    vessel_distance = np.linalg.norm(
        current - vessel
    )

    delta_pos = (
        error / 0.01
    )

    if np.abs(delta_pos).max() > 1:

        delta_pos /= (
            np.abs(delta_pos).max()
        )


    # ========================================================
    # UNIFORM FINE
    # ========================================================

    if controller == "uniform":

        scale = FINE_SCALE

        mode = "FINE"


    # ========================================================
    # GOAL-AWARE
    # ========================================================

    elif controller == "goal":

        if (
            goal_distance
            < GOAL_FINE_DISTANCE
        ):

            scale = FINE_SCALE

            mode = "FINE"

        else:

            scale = COARSE_SCALE

            mode = "COARSE"


    # ========================================================
    # PREDICTIVE RISK-AWARE
    # ========================================================

    elif controller == "risk":

        predicted_delta = (
            delta_pos
            * COARSE_SCALE
        )

        predicted_motion = (
            predicted_delta
            * 0.01
            * env.SCALING
        )

        predicted_position = (
            current
            + predicted_motion
        )

        predicted_clearance = (
            segment_point_distance(
                current,
                predicted_position,
                vessel
            )
        )

        if (
            predicted_clearance
            < RISK_RADIUS

            or vessel_distance
            < RISK_RADIUS

            or goal_distance
            < GOAL_FINE_DISTANCE
        ):

            scale = FINE_SCALE

            mode = "FINE"

        else:

            scale = COARSE_SCALE

            mode = "COARSE"


    else:

        raise ValueError(
            controller
        )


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
        goal_distance,
        vessel_distance
    )


# ============================================================
# CAMERA
# ============================================================

def capture_frame(
    start,
    target
):

    midpoint = (
        start + target
    ) / 2.0


    # Camera looks toward the task workspace.
    view_matrix = (
        p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=
                midpoint.tolist(),

            distance=1.25,

            yaw=90,

            pitch=-35,

            roll=0,

            upAxisIndex=2
        )
    )


    projection_matrix = (
        p.computeProjectionMatrixFOV(
            fov=55,
            aspect=WIDTH / HEIGHT,
            nearVal=0.01,
            farVal=10.0
        )
    )


    image = p.getCameraImage(
        width=WIDTH,
        height=HEIGHT,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL
    )


    rgba = np.reshape(
        image[2],
        (
            HEIGHT,
            WIDTH,
            4
        )
    )


    rgb = (
        rgba[:, :, :3]
        .astype(np.uint8)
    )


    return rgb


# ============================================================
# DRAW CRITICAL ANATOMY
# ============================================================

def draw_critical_anatomy(
    vessel
):

    # --------------------------------------------------------
    # Actual critical structure
    # --------------------------------------------------------

    vessel_visual = (
        p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=0.025,
            rgbaColor=[
                1.0,
                0.0,
                0.0,
                1.0
            ]
        )
    )


    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=
            vessel_visual,
        basePosition=
            vessel.tolist()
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
                0.18
            ]
        )
    )


    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=
            danger_visual,
        basePosition=
            vessel.tolist()
    )


    # --------------------------------------------------------
    # Larger warning / risk region
    # --------------------------------------------------------

    risk_visual = (
        p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=RISK_RADIUS,
            rgbaColor=[
                1.0,
                0.55,
                0.0,
                0.08
            ]
        )
    )


    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=
            risk_visual,
        basePosition=
            vessel.tolist()
    )


# ============================================================
# RECORD ONE CONTROLLER
# ============================================================

def record_controller(
    controller
):

    print("\n")
    print("=" * 60)

    print(
        f" RECORDING: "
        f"{LABELS[controller]}"
    )

    print("=" * 60)


    # Human mode gives you a live PyBullet window
    # while the video is being recorded.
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


    vessel = create_vessel(
        start,
        target
    )


    draw_critical_anatomy(
        vessel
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
        "Critical anatomy:",
        np.round(
            vessel,
            4
        )
    )


    filename = os.path.join(
        OUTPUT_DIR,
        f"{controller}_demo.mp4"
    )


    writer = imageio.get_writer(
        filename,
        fps=FPS,
        codec="libx264",
        quality=8
    )


    # --------------------------------------------------------
    # Opening pause
    # --------------------------------------------------------

    opening_frame = (
        capture_frame(
            start,
            target
        )
    )


    for _ in range(
        FPS * 2
    ):

        writer.append_data(
            opening_frame
        )


    previous_mode = None

    minimum_clearance = float(
        "inf"
    )


    # ========================================================
    # CONTROL LOOP
    # ========================================================

    for step in range(100):

        previous_position = (
            obs[
                "achieved_goal"
            ].copy()
        )


        (
            action,
            mode,
            goal_distance,
            vessel_distance
        ) = make_action(
            env,
            obs,
            controller,
            vessel
        )


        if mode != previous_mode:

            print(
                f"\n>>> "
                f"{LABELS[controller]} "
                f"SWITCHED TO "
                f"{mode} "
                f"at step {step}"
            )

            previous_mode = mode


        print(
            f"Step {step:02d} | "
            f"{mode:6s} | "
            f"Goal "
            f"{goal_distance:.4f} | "
            f"Risk "
            f"{vessel_distance:.4f}"
        )


        obs, reward, done, info = (
            env.step(action)
        )


        current_position = (
            obs[
                "achieved_goal"
            ].copy()
        )


        clearance = (
            segment_point_distance(
                previous_position,
                current_position,
                vessel
            )
        )


        minimum_clearance = min(
            minimum_clearance,
            clearance
        )


        frame = capture_frame(
            start,
            target
        )


        for _ in range(
            FRAME_REPEAT
        ):

            writer.append_data(
                frame
            )


        # Slow the live GUI too.
        time.sleep(
            0.15
        )


        if info["is_success"]:

            print(
                "\nSUCCESS"
            )

            print(
                "Steps:",
                step + 1
            )

            print(
                "Minimum clearance:",
                round(
                    minimum_clearance,
                    4
                )
            )


            # End pause
            final_frame = (
                capture_frame(
                    start,
                    target
                )
            )


            for _ in range(
                FPS * 2
            ):

                writer.append_data(
                    final_frame
                )


            break


    writer.close()

    env.close()


    print(
        "\nSaved:"
    )

    print(
        filename
    )


# ============================================================
# MAIN
# ============================================================

print("\n============================================================")
print(" PRESENTATION VIDEO RECORDER")
print("============================================================")

print(
    "This will create three MP4 videos:"
)

print(
    "1. Uniform Fine"
)

print(
    "2. Goal-Aware"
)

print(
    "3. Predictive Risk-Aware"
)

print(
    "============================================================"
)


for controller in CONTROLLERS:

    record_controller(
        controller
    )


print("\n============================================================")
print(" ALL VIDEOS COMPLETE")
print("============================================================")

print(
    f"Videos saved in: "
    f"{OUTPUT_DIR}"
)

print("============================================================\n")
