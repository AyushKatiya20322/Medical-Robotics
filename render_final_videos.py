import os
import shutil
import subprocess
import numpy as np
import pybullet as p

from PIL import Image, ImageDraw, ImageFont
from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# FINAL SURROL PRESENTATION VIDEO RENDERER
#
# Held-out Trial 6
#
# Same task/anatomy realization for all controllers:
#   Task seed  = 50005
#   Phase seed = 60005
#
# Videos:
#   01_uniform_failure.mp4
#   02_risk_failure.mp4
#   03_hold_failure.mp4
#   04_evade_success.mp4
# ============================================================


# ============================================================
# HELD-OUT TRIAL
# ============================================================

TRIAL = 6

TASK_SEED = 50005
PHASE_SEED = 60005

MOTION_AMPLITUDE = 0.04
MOTION_PERIOD_STEPS = 24

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06
RISK_RADIUS = 0.11


# ============================================================
# FROZEN CONTROLLER PARAMETERS
# ============================================================

FINE_SCALE = 0.30
COARSE_SCALE = 0.60
EVADE_SCALE = 0.25

GOAL_FINE_DISTANCE = 0.15

MAX_STEPS = 100


# ============================================================
# VIDEO SETTINGS
# ============================================================

WIDTH = 1280
HEIGHT = 720

FPS = 30

# Number of rendered frames for each controller decision.
FRAMES_PER_STEP = 10

# Intro/result card durations.
INTRO_SECONDS = 2.0
RESULT_SECONDS = 3.0

OUTPUT_DIR = "project/final_videos"
TEMP_ROOT = "project/final_video_frames"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    TEMP_ROOT,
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


OUTPUT_NAMES = {
    "uniform":
        "01_uniform_failure.mp4",

    "risk":
        "02_risk_failure.mp4",

    "hold":
        "03_hold_failure.mp4",

    "evade":
        "04_evade_success.mp4"
}


# ============================================================
# COLORS
# ============================================================

WHITE = (
    245,
    245,
    245
)

BLACK = (
    20,
    20,
    20
)

GREEN = (
    45,
    210,
    95
)

ORANGE = (
    245,
    160,
    45
)

RED = (
    235,
    65,
    65
)

PURPLE = (
    175,
    90,
    230
)

CYAN = (
    50,
    195,
    235
)

BLUE = (
    70,
    145,
    245
)

GRAY = (
    185,
    185,
    185
)


MODE_COLORS = {
    "COARSE": ORANGE,
    "FINE": GREEN,
    "HOLD": PURPLE,
    "EVADE": CYAN
}


# ============================================================
# FONT HELPERS
# ============================================================

def get_font(size):

    possible_fonts = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
    ]

    for path in possible_fonts:

        if os.path.exists(path):

            return ImageFont.truetype(
                path,
                size=size
            )

    return ImageFont.load_default()


FONT_TITLE = get_font(38)
FONT_SUBTITLE = get_font(25)
FONT_HUD = get_font(24)
FONT_SMALL = get_font(19)
FONT_RESULT = get_font(42)


# ============================================================
# GEOMETRY
# ============================================================

def normalize(vector):

    norm = np.linalg.norm(vector)

    if norm < 1e-10:

        return np.zeros_like(
            vector
        )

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

    return perpendicular / norm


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
# ANATOMY VISUALIZATION
# ============================================================

def create_anatomy_visuals(
    initial_position
):

    risk_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=RISK_RADIUS,
        rgbaColor=[
            1.0,
            0.65,
            0.0,
            0.08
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
            0.18
        ]
    )

    danger_body = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=
            danger_visual,
        basePosition=
            initial_position.tolist()
    )


    center_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=0.022,
        rgbaColor=[
            0.8,
            0.0,
            0.0,
            1.0
        ]
    )

    center_body = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=
            center_visual,
        basePosition=
            initial_position.tolist()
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
# CAMERA
# ============================================================

def make_camera(
    target_position
):

    view_matrix = (
        p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=
                target_position.tolist(),
            distance=1.0,
            yaw=35,
            pitch=-35,
            roll=0,
            upAxisIndex=2
        )
    )

    projection_matrix = (
        p.computeProjectionMatrixFOV(
            fov=55,
            aspect=
                WIDTH / HEIGHT,
            nearVal=0.01,
            farVal=10.0
        )
    )

    return (
        view_matrix,
        projection_matrix
    )


# ============================================================
# FRAME CAPTURE
# ============================================================

def capture_raw_frame(
    view_matrix,
    projection_matrix
):

    image_data = (
        p.getCameraImage(
            width=WIDTH,
            height=HEIGHT,
            viewMatrix=view_matrix,
            projectionMatrix=
                projection_matrix,
            renderer=
                p.ER_BULLET_HARDWARE_OPENGL
        )
    )


    rgba = np.reshape(
        image_data[2],
        (
            HEIGHT,
            WIDTH,
            4
        )
    )


    rgb = (
        rgba[
            :,
            :,
            :3
        ]
        .astype(
            np.uint8
        )
    )


    return Image.fromarray(
        rgb
    )


# ============================================================
# VIDEO OVERLAY
# ============================================================

def add_overlay(
    image,
    controller,
    step,
    mode,
    goal_distance,
    clearance,
    minimum_clearance,
    violation_seen,
    intro=False,
    final=False,
    success=True
):

    image = image.convert(
        "RGB"
    )

    draw = ImageDraw.Draw(
        image,
        "RGBA"
    )


    # --------------------------------------------------------
    # Top title band
    # --------------------------------------------------------

    draw.rounded_rectangle(
        (
            25,
            20,
            WIDTH - 25,
            100
        ),
        radius=18,
        fill=(
            10,
            15,
            25,
            210
        )
    )


    draw.text(
        (
            50,
            35
        ),
        DISPLAY_NAMES[
            controller
        ],
        font=FONT_TITLE,
        fill=WHITE
    )


    draw.text(
        (
            WIDTH - 310,
            46
        ),
        "Held-out Trial 6",
        font=FONT_SMALL,
        fill=GRAY
    )


    # --------------------------------------------------------
    # Intro card
    # --------------------------------------------------------

    if intro:

        draw.rounded_rectangle(
            (
                310,
                220,
                970,
                510
            ),
            radius=25,
            fill=(
                10,
                15,
                25,
                225
            )
        )


        draw.text(
            (
                355,
                260
            ),
            DISPLAY_NAMES[
                controller
            ],
            font=FONT_RESULT,
            fill=WHITE
        )


        draw.text(
            (
                355,
                330
            ),
            "Dynamic critical anatomy",
            font=FONT_SUBTITLE,
            fill=WHITE
        )


        draw.text(
            (
                355,
                375
            ),
            "Danger threshold: 0.060",
            font=FONT_SUBTITLE,
            fill=RED
        )


        draw.text(
            (
                355,
                420
            ),
            "Same task + anatomy phase",
            font=FONT_SMALL,
            fill=GRAY
        )


        return image


    # --------------------------------------------------------
    # Final result card
    # --------------------------------------------------------

    if final:

        if violation_seen:

            result_text = (
                "DANGER-ZONE VIOLATION"
            )

            result_color = RED

        else:

            result_text = (
                "NO OBSERVED VIOLATION"
            )

            result_color = GREEN


        draw.rounded_rectangle(
            (
                260,
                215,
                1020,
                525
            ),
            radius=25,
            fill=(
                10,
                15,
                25,
                230
            )
        )


        draw.text(
            (
                325,
                260
            ),
            "TASK COMPLETE",
            font=FONT_RESULT,
            fill=WHITE
        )


        draw.text(
            (
                325,
                330
            ),
            result_text,
            font=FONT_RESULT,
            fill=result_color
        )


        draw.text(
            (
                325,
                410
            ),
            (
                "Minimum clearance: "
                f"{minimum_clearance:.4f}"
            ),
            font=FONT_SUBTITLE,
            fill=WHITE
        )


        draw.text(
            (
                325,
                455
            ),
            "Danger threshold: 0.0600",
            font=FONT_SUBTITLE,
            fill=GRAY
        )


        return image


    # --------------------------------------------------------
    # Left HUD
    # --------------------------------------------------------

    draw.rounded_rectangle(
        (
            30,
            125,
            365,
            390
        ),
        radius=18,
        fill=(
            10,
            15,
            25,
            205
        )
    )


    mode_color = MODE_COLORS[
        mode
    ]


    draw.text(
        (
            55,
            150
        ),
        "MODE",
        font=FONT_SMALL,
        fill=GRAY
    )


    draw.text(
        (
            55,
            180
        ),
        mode,
        font=FONT_TITLE,
        fill=mode_color
    )


    draw.text(
        (
            55,
            240
        ),
        f"Step: {step:02d}",
        font=FONT_HUD,
        fill=WHITE
    )


    draw.text(
        (
            55,
            280
        ),
        (
            "Goal distance: "
            f"{goal_distance:.3f}"
        ),
        font=FONT_HUD,
        fill=WHITE
    )


    # --------------------------------------------------------
    # Clearance status
    # --------------------------------------------------------

    if clearance < DANGER_RADIUS:

        clearance_color = RED
        status = "DANGER"

    elif clearance < RISK_RADIUS:

        clearance_color = ORANGE
        status = "RISK"

    else:

        clearance_color = GREEN
        status = "SAFE"


    draw.text(
        (
            55,
            320
        ),
        (
            "Clearance: "
            f"{clearance:.3f}"
        ),
        font=FONT_HUD,
        fill=clearance_color
    )


    draw.text(
        (
            55,
            355
        ),
        status,
        font=FONT_HUD,
        fill=clearance_color
    )


    # --------------------------------------------------------
    # Bottom legend
    # --------------------------------------------------------

    draw.rounded_rectangle(
        (
            30,
            HEIGHT - 90,
            WIDTH - 30,
            HEIGHT - 25
        ),
        radius=15,
        fill=(
            10,
            15,
            25,
            190
        )
    )


    legend = [
        (
            "COARSE",
            ORANGE
        ),
        (
            "FINE",
            GREEN
        ),
        (
            "HOLD",
            PURPLE
        ),
        (
            "EVADE",
            CYAN
        )
    ]


    x = 60

    for label, color in legend:

        draw.ellipse(
            (
                x,
                HEIGHT - 67,
                x + 18,
                HEIGHT - 49
            ),
            fill=color
        )


        draw.text(
            (
                x + 28,
                HEIGHT - 73
            ),
            label,
            font=FONT_SMALL,
            fill=WHITE
        )


        x += 185


    draw.text(
        (
            WIDTH - 315,
            HEIGHT - 73
        ),
        "Danger threshold = 0.060",
        font=FONT_SMALL,
        fill=RED
    )


    return image


# ============================================================
# SAVE FRAME
# ============================================================

def save_frame(
    image,
    frame_dir,
    frame_number
):

    filename = os.path.join(
        frame_dir,
        f"frame_{frame_number:06d}.png"
    )


    image.save(
        filename,
        compress_level=1
    )


# ============================================================
# ENCODE MP4
# ============================================================

def encode_video(
    frame_dir,
    output_path
):

    command = [
        "ffmpeg",
        "-y",

        "-framerate",
        str(FPS),

        "-i",
        os.path.join(
            frame_dir,
            "frame_%06d.png"
        ),

        "-c:v",
        "libx264",

        "-preset",
        "medium",

        "-crf",
        "18",

        "-pix_fmt",
        "yuv420p",

        "-movflags",
        "+faststart",

        output_path
    ]


    print("\nEncoding:")
    print(output_path)


    subprocess.run(
        command,
        check=True
    )


# ============================================================
# RENDER ONE CONTROLLER
# ============================================================

def render_controller(
    controller
):

    print("\n")
    print("=" * 78)
    print(
        f"RENDERING: "
        f"{DISPLAY_NAMES[controller]}"
    )
    print("=" * 78)


    frame_dir = os.path.join(
        TEMP_ROOT,
        controller
    )


    if os.path.exists(
        frame_dir
    ):

        shutil.rmtree(
            frame_dir
        )


    os.makedirs(
        frame_dir,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Start SurRoL.
    #
    # We use GUI because your WSL OpenGL setup is already
    # verified and working.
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
    # Start/target visualization
    # --------------------------------------------------------

    start_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=0.018,
        rgbaColor=[
            0.0,
            0.8,
            0.0,
            1.0
        ]
    )


    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=
            start_visual,
        basePosition=
            start.tolist()
    )


    target_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=0.020,
        rgbaColor=[
            0.0,
            0.25,
            1.0,
            1.0
        ]
    )


    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=
            target_visual,
        basePosition=
            target.tolist()
    )


    view_matrix, projection_matrix = (
        make_camera(
            midpoint
        )
    )


    frame_number = 0


    # ========================================================
    # INTRO
    # ========================================================

    intro_frames = int(
        INTRO_SECONDS
        * FPS
    )


    for _ in range(
        intro_frames
    ):

        image = capture_raw_frame(
            view_matrix,
            projection_matrix
        )


        image = add_overlay(
            image=image,
            controller=controller,
            step=0,
            mode="FINE",
            goal_distance=
                np.linalg.norm(
                    target - start
                ),
            clearance=
                np.linalg.norm(
                    start
                    - initial_anatomy
                ),
            minimum_clearance=
                np.inf,
            violation_seen=False,
            intro=True
        )


        save_frame(
            image,
            frame_dir,
            frame_number
        )


        frame_number += 1


    # ========================================================
    # SIMULATION
    # ========================================================

    minimum_clearance = float(
        "inf"
    )


    violation_seen = False


    coarse_steps = 0
    fine_steps = 0
    hold_steps = 0
    evade_steps = 0


    success = False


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


        robot_before = (
            obs[
                "achieved_goal"
            ].copy()
        )


        # ----------------------------------------------------
        # Execute controller decision
        # ----------------------------------------------------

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


        clearance = (
            moving_segment_distance(
                robot_before,
                robot_after,
                anatomy_now,
                anatomy_next
            )
        )


        minimum_clearance = min(
            minimum_clearance,
            clearance
        )


        if (
            clearance
            < DANGER_RADIUS
        ):

            violation_seen = True


        # ----------------------------------------------------
        # Persistent trajectory
        # ----------------------------------------------------

        mode_rgb = (
            MODE_COLORS[
                mode
            ]
        )


        p.addUserDebugLine(
            robot_before.tolist(),
            robot_after.tolist(),
            lineColorRGB=[
                mode_rgb[0] / 255.0,
                mode_rgb[1] / 255.0,
                mode_rgb[2] / 255.0
            ],
            lineWidth=5,
            lifeTime=0
        )


        # ----------------------------------------------------
        # Render repeated frames for this control decision.
        #
        # This deliberately emphasizes discrete controller
        # decisions and makes HOLD/EVADE easy to see.
        # ----------------------------------------------------

        for interpolation_frame in range(
            FRAMES_PER_STEP
        ):

            fraction = (
                (
                    interpolation_frame
                    + 1
                )
                / FRAMES_PER_STEP
            )


            interpolated_anatomy = (
                anatomy_now
                + fraction
                * (
                    anatomy_next
                    - anatomy_now
                )
            )


            update_anatomy_visuals(
                anatomy_bodies,
                interpolated_anatomy
            )


            image = capture_raw_frame(
                view_matrix,
                projection_matrix
            )


            image = add_overlay(
                image=image,
                controller=controller,
                step=step,
                mode=mode,
                goal_distance=
                    decision[
                        "goal_distance"
                    ],
                clearance=
                    clearance,
                minimum_clearance=
                    minimum_clearance,
                violation_seen=
                    violation_seen
            )


            save_frame(
                image,
                frame_dir,
                frame_number
            )


            frame_number += 1


        print(
            f"Step {step:02d} | "
            f"{mode:6s} | "
            f"Clr {clearance:.4f} | "
            f"Min {minimum_clearance:.4f} | "
            f"Violation "
            f"{int(violation_seen)}"
        )


        if info[
            "is_success"
        ]:

            success = True

            break


    # ========================================================
    # RESULT CARD
    # ========================================================

    final_image = capture_raw_frame(
        view_matrix,
        projection_matrix
    )


    result_frames = int(
        RESULT_SECONDS
        * FPS
    )


    for _ in range(
        result_frames
    ):

        image = final_image.copy()


        image = add_overlay(
            image=image,
            controller=controller,
            step=step,
            mode=mode,
            goal_distance=
                np.linalg.norm(
                    obs["desired_goal"]
                    - obs["achieved_goal"]
                ),
            clearance=
                minimum_clearance,
            minimum_clearance=
                minimum_clearance,
            violation_seen=
                violation_seen,
            final=True,
            success=
                success
        )


        save_frame(
            image,
            frame_dir,
            frame_number
        )


        frame_number += 1


    # ========================================================
    # CLOSE SIMULATION
    # ========================================================

    env.close()


    # ========================================================
    # ENCODE VIDEO
    # ========================================================

    output_path = os.path.join(
        OUTPUT_DIR,
        OUTPUT_NAMES[
            controller
        ]
    )


    encode_video(
        frame_dir,
        output_path
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n")
    print("-" * 78)

    print(
        f"Controller: "
        f"{DISPLAY_NAMES[controller]}"
    )

    print(
        f"Frames: "
        f"{frame_number}"
    )

    print(
        f"Minimum clearance: "
        f"{minimum_clearance:.6f}"
    )

    print(
        f"Violation: "
        f"{violation_seen}"
    )

    print(
        f"Success: "
        f"{success}"
    )

    print(
        f"COARSE steps: "
        f"{coarse_steps}"
    )

    print(
        f"FINE steps: "
        f"{fine_steps}"
    )

    print(
        f"HOLD cycles: "
        f"{hold_steps}"
    )

    print(
        f"EVADE steps: "
        f"{evade_steps}"
    )

    print(
        f"Video: "
        f"{output_path}"
    )

    print("-" * 78)


    # --------------------------------------------------------
    # Remove temporary PNGs after successful encoding.
    # --------------------------------------------------------

    shutil.rmtree(
        frame_dir
    )


# ============================================================
# MAIN
# ============================================================

print("\n")
print("=" * 78)
print(" FINAL SURROL VIDEO RENDERER")
print("=" * 78)

print(
    f"Held-out trial: "
    f"{TRIAL}"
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
    f"Resolution: "
    f"{WIDTH}x{HEIGHT}"
)

print(
    f"FPS: "
    f"{FPS}"
)

print(
    f"Frames per control step: "
    f"{FRAMES_PER_STEP}"
)

print("=" * 78)


for controller in CONTROLLERS:

    render_controller(
        controller
    )


print("\n")
print("=" * 78)
print(" ALL PRESENTATION VIDEOS COMPLETE")
print("=" * 78)


for controller in CONTROLLERS:

    path = os.path.join(
        OUTPUT_DIR,
        OUTPUT_NAMES[
            controller
        ]
    )

    print(
        f"  {path}"
    )


print("=" * 78)
