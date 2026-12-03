import os
import gc
import numpy as np
import imageio
import pybullet as p

from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = "project/videos_detailed"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# CONTROLLER PARAMETERS
# ============================================================

FINE_SCALE = 0.30
COARSE_SCALE = 0.60

GOAL_FINE_DISTANCE = 0.15


# ============================================================
# CRITICAL ANATOMY PARAMETERS
# ============================================================

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06

RISK_RADIUS = 0.11


# ============================================================
# UNCERTAINTY PARAMETERS
# ============================================================

FINE_NOISE_STD = 0.02

STRESS_COARSE_NOISE_STD = 0.18


# ============================================================
# VIDEO SETTINGS
# ============================================================

WIDTH = 1280
HEIGHT = 720

FPS = 20

# Each simulation step stays visible for this many video frames.
FRAMES_PER_STEP = 8

# Pauses.
INTRO_SECONDS = 3
MODE_SWITCH_SECONDS = 1
FINAL_SECONDS = 4


# ============================================================
# CONTROLLER LABELS
# ============================================================

LABELS = {
    "uniform": "UNIFORM FINE",
    "goal": "GOAL-AWARE",
    "risk": "PREDICTIVE RISK-AWARE"
}


# ============================================================
# FONT
# ============================================================

def get_font(size, bold=False):

    candidates = []

    if bold:

        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
        ]

    else:

        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
        ]

    for path in candidates:

        if os.path.exists(path):

            return ImageFont.truetype(
                path,
                size
            )

    return ImageFont.load_default()


FONT_SMALL = get_font(22)
FONT_MEDIUM = get_font(28)
FONT_MEDIUM_BOLD = get_font(28, True)
FONT_LARGE = get_font(40, True)
FONT_HUGE = get_font(54, True)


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

    vessel = (
        midpoint
        + perpendicular
        * VESSEL_OFFSET
    )

    return vessel


# ============================================================
# SEGMENT-TO-POINT DISTANCE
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
    # UNIFORM
    # ========================================================

    if controller == "uniform":

        scale = FINE_SCALE
        mode = "FINE"

        predicted_clearance = None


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

        predicted_clearance = None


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
            f"Unknown controller: {controller}"
        )


    delta_pos *= scale


    action = np.array([
        delta_pos[0],
        delta_pos[1],
        delta_pos[2],
        0.0,
        0.0
    ])


    return {
        "action": action,
        "mode": mode,
        "scale": scale,
        "goal_distance": goal_distance,
        "vessel_distance": vessel_distance,
        "predicted_clearance": predicted_clearance
    }


# ============================================================
# DRAW CRITICAL ANATOMY
# ============================================================

def draw_critical_anatomy(vessel):

    # --------------------------------------------------------
    # RISK / WARNING REGION
    # --------------------------------------------------------

    risk_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=RISK_RADIUS,
        rgbaColor=[
            1.0,
            0.65,
            0.0,
            0.10
        ]
    )

    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=risk_visual,
        basePosition=vessel.tolist()
    )


    # --------------------------------------------------------
    # DANGER REGION
    # --------------------------------------------------------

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

    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=danger_visual,
        basePosition=vessel.tolist()
    )


    # --------------------------------------------------------
    # CRITICAL STRUCTURE
    # --------------------------------------------------------

    vessel_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=0.025,
        rgbaColor=[
            0.85,
            0.0,
            0.0,
            1.0
        ]
    )

    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=vessel_visual,
        basePosition=vessel.tolist()
    )


# ============================================================
# DEBUG MARKERS
# ============================================================

def draw_world_markers(
    start,
    target,
    vessel
):

    # Start marker
    p.addUserDebugText(
        "START",
        start.tolist(),
        textColorRGB=[
            0.1,
            0.8,
            0.1
        ],
        textSize=1.2,
        lifeTime=0
    )


    # Target marker
    p.addUserDebugText(
        "TARGET",
        target.tolist(),
        textColorRGB=[
            0.1,
            0.3,
            1.0
        ],
        textSize=1.2,
        lifeTime=0
    )


    # Critical anatomy label
    label_position = (
        vessel
        + np.array([
            0.0,
            0.0,
            0.08
        ])
    )

    p.addUserDebugText(
        "CRITICAL ANATOMY",
        label_position.tolist(),
        textColorRGB=[
            1.0,
            0.1,
            0.1
        ],
        textSize=1.1,
        lifeTime=0
    )


# ============================================================
# CAMERA
# ============================================================

def capture_simulation_frame(
    start,
    target
):

    midpoint = (
        start + target
    ) / 2.0


    view_matrix = (
        p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=
                midpoint.tolist(),

            distance=1.10,

            yaw=80,

            pitch=-32,

            roll=0,

            upAxisIndex=2
        )
    )


    projection_matrix = (
        p.computeProjectionMatrixFOV(
            fov=50,
            aspect=WIDTH / HEIGHT,
            nearVal=0.01,
            farVal=10.0
        )
    )


    image = p.getCameraImage(
        width=WIDTH,
        height=HEIGHT,
        viewMatrix=view_matrix,
        projectionMatrix=
            projection_matrix,
        renderer=
            p.ER_BULLET_HARDWARE_OPENGL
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
# TRANSPARENT OVERLAY PANEL
# ============================================================

def transparent_rectangle(
    image,
    box,
    fill,
    alpha
):

    overlay = Image.new(
        "RGBA",
        image.size,
        (
            0,
            0,
            0,
            0
        )
    )

    overlay_draw = ImageDraw.Draw(
        overlay
    )

    overlay_draw.rounded_rectangle(
        box,
        radius=18,
        fill=fill + (alpha,)
    )

    return Image.alpha_composite(
        image.convert("RGBA"),
        overlay
    )


# ============================================================
# STATUS BAR
# ============================================================

def make_progress_bar(
    draw,
    x,
    y,
    width,
    height,
    value,
    maximum,
    label
):

    draw.text(
        (
            x,
            y - 30
        ),
        label,
        font=FONT_SMALL,
        fill=(
            255,
            255,
            255
        )
    )

    draw.rounded_rectangle(
        (
            x,
            y,
            x + width,
            y + height
        ),
        radius=8,
        fill=(
            70,
            70,
            70
        )
    )

    ratio = (
        min(
            max(
                value / maximum,
                0.0
            ),
            1.0
        )
    )

    fill_width = (
        width * ratio
    )

    draw.rounded_rectangle(
        (
            x,
            y,
            x + fill_width,
            y + height
        ),
        radius=8,
        fill=(
            220,
            220,
            220
        )
    )


# ============================================================
# ADD INFORMATION OVERLAY
# ============================================================

def add_overlay(
    frame,
    controller,
    step,
    mode,
    scale,
    goal_distance,
    vessel_distance,
    minimum_clearance,
    predicted_clearance,
    success=False,
    violation=False,
    message=None,
    noise_std=None
):

    image = Image.fromarray(
        frame
    ).convert("RGBA")


    # ========================================================
    # TOP TITLE BAR
    # ========================================================

    image = transparent_rectangle(
        image,
        (
            25,
            20,
            WIDTH - 25,
            105
        ),
        (
            10,
            10,
            10
        ),
        190
    )


    draw = ImageDraw.Draw(
        image
    )


    draw.text(
        (
            50,
            35
        ),
        LABELS[controller],
        font=FONT_LARGE,
        fill=(
            255,
            255,
            255
        )
    )


    # --------------------------------------------------------
    # MODE INDICATOR
    # --------------------------------------------------------

    if mode == "FINE":

        mode_color = (
            80,
            220,
            120
        )

    else:

        mode_color = (
            255,
            190,
            60
        )


    draw.rounded_rectangle(
        (
            WIDTH - 270,
            35,
            WIDTH - 55,
            90
        ),
        radius=14,
        fill=mode_color
    )


    draw.text(
        (
            WIDTH - 240,
            46
        ),
        f"{mode} MODE",
        font=FONT_MEDIUM_BOLD,
        fill=(
            0,
            0,
            0
        )
    )


    # ========================================================
    # LEFT INFORMATION PANEL
    # ========================================================

    image = transparent_rectangle(
        image,
        (
            25,
            130,
            410,
            500
        ),
        (
            10,
            10,
            10
        ),
        180
    )


    draw = ImageDraw.Draw(
        image
    )


    y = 155

    line_gap = 43


    draw.text(
        (
            50,
            y
        ),
        f"Control step: {step}",
        font=FONT_MEDIUM,
        fill="white"
    )

    y += line_gap


    draw.text(
        (
            50,
            y
        ),
        f"Action scale: {scale:.2f}",
        font=FONT_MEDIUM,
        fill="white"
    )

    y += line_gap


    draw.text(
        (
            50,
            y
        ),
        f"Goal distance: {goal_distance:.4f}",
        font=FONT_MEDIUM,
        fill="white"
    )

    y += line_gap


    draw.text(
        (
            50,
            y
        ),
        f"Current anatomy dist: {vessel_distance:.4f}",
        font=FONT_SMALL,
        fill="white"
    )

    y += line_gap


    draw.text(
        (
            50,
            y
        ),
        f"Minimum clearance: {minimum_clearance:.4f}",
        font=FONT_SMALL,
        fill="white"
    )

    y += line_gap


    draw.text(
        (
            50,
            y
        ),
        f"Danger threshold: {DANGER_RADIUS:.2f}",
        font=FONT_SMALL,
        fill=(
            255,
            120,
            120
        )
    )

    y += line_gap


    draw.text(
        (
            50,
            y
        ),
        f"Risk threshold: {RISK_RADIUS:.2f}",
        font=FONT_SMALL,
        fill=(
            255,
            210,
            100
        )
    )


    if predicted_clearance is not None:

        y += line_gap

        draw.text(
            (
                50,
                y
            ),
            f"Predicted coarse clearance: "
            f"{predicted_clearance:.4f}",
            font=FONT_SMALL,
            fill=(
                180,
                220,
                255
            )
        )


    # ========================================================
    # NOISE INDICATOR
    # ========================================================

    if noise_std is not None:

        image = transparent_rectangle(
            image,
            (
                WIDTH - 390,
                HEIGHT - 120,
                WIDTH - 25,
                HEIGHT - 25
            ),
            (
                10,
                10,
                10
            ),
            180
        )

        draw = ImageDraw.Draw(
            image
        )

        draw.text(
            (
                WIDTH - 360,
                HEIGHT - 100
            ),
            f"Execution uncertainty sigma = "
            f"{noise_std:.2f}",
            font=FONT_SMALL,
            fill="white"
        )


    # ========================================================
    # SAFETY STATE
    # ========================================================

    if minimum_clearance < DANGER_RADIUS:

        safety_text = "DANGER-ZONE INCURSION"
        safety_color = (
            255,
            70,
            70
        )

    else:

        safety_text = "SAFE CLEARANCE"
        safety_color = (
            80,
            220,
            120
        )


    draw.rounded_rectangle(
        (
            25,
            HEIGHT - 105,
            390,
            HEIGHT - 35
        ),
        radius=14,
        fill=safety_color
    )


    draw.text(
        (
            50,
            HEIGHT - 88
        ),
        safety_text,
        font=FONT_MEDIUM_BOLD,
        fill=(
            0,
            0,
            0
        )
    )


    # ========================================================
    # SPECIAL MESSAGE
    # ========================================================

    if message is not None:

        image = transparent_rectangle(
            image,
            (
                430,
                540,
                WIDTH - 430,
                650
            ),
            (
                0,
                0,
                0
            ),
            210
        )

        draw = ImageDraw.Draw(
            image
        )

        bbox = draw.textbbox(
            (
                0,
                0
            ),
            message,
            font=FONT_MEDIUM_BOLD
        )

        text_width = (
            bbox[2] - bbox[0]
        )

        draw.text(
            (
                WIDTH / 2
                - text_width / 2,
                575
            ),
            message,
            font=FONT_MEDIUM_BOLD,
            fill=(
                255,
                255,
                255
            )
        )


    # ========================================================
    # SUCCESS SCREEN
    # ========================================================

    if success:

        image = transparent_rectangle(
            image,
            (
                400,
                230,
                WIDTH - 400,
                460
            ),
            (
                0,
                0,
                0
            ),
            220
        )

        draw = ImageDraw.Draw(
            image
        )

        if violation:

            result_text = "SUCCESS + SAFETY VIOLATION"
            result_color = (
                255,
                100,
                100
            )

        else:

            result_text = "SUCCESS"
            result_color = (
                100,
                255,
                150
            )


        bbox = draw.textbbox(
            (
                0,
                0
            ),
            result_text,
            font=FONT_HUGE
        )

        text_width = (
            bbox[2] - bbox[0]
        )


        draw.text(
            (
                WIDTH / 2
                - text_width / 2,
                260
            ),
            result_text,
            font=FONT_HUGE,
            fill=result_color
        )


        summary = (
            f"{step} control steps   |   "
            f"minimum clearance "
            f"{minimum_clearance:.4f}"
        )


        bbox = draw.textbbox(
            (
                0,
                0
            ),
            summary,
            font=FONT_MEDIUM
        )

        text_width = (
            bbox[2] - bbox[0]
        )


        draw.text(
            (
                WIDTH / 2
                - text_width / 2,
                355
            ),
            summary,
            font=FONT_MEDIUM,
            fill="white"
        )


    return np.array(
        image.convert("RGB")
    )


# ============================================================
# WRITE REPEATED FRAME
# ============================================================

def write_repeated(
    writer,
    frame,
    count
):

    for _ in range(count):

        writer.append_data(
            frame
        )


# ============================================================
# RECORD ONE RUN
# ============================================================

def record_run(
    controller,
    filename,
    task_seed,
    noise_seed=None,
    stress=False
):

    print("\n")
    print("=" * 70)

    print(
        f"Recording {LABELS[controller]}"
    )

    print(
        f"Task seed: {task_seed}"
    )

    print(
        f"Stress: {stress}"
    )

    print("=" * 70)


    env = NeedleReach(
        render_mode="human"
    )


    np.random.seed(
        task_seed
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


    draw_world_markers(
        start,
        target,
        vessel
    )


    # --------------------------------------------------------
    # Noise RNG
    # --------------------------------------------------------

    if noise_seed is None:

        rng = None

    else:

        rng = np.random.RandomState(
            noise_seed
        )


    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )


    writer = imageio.get_writer(
        output_path,
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=None
    )


    minimum_clearance = float(
        "inf"
    )

    previous_mode = None


    # ========================================================
    # INTRO FRAME
    # ========================================================

    initial_info = make_action(
        env,
        obs,
        controller,
        vessel
    )


    raw_frame = (
        capture_simulation_frame(
            start,
            target
        )
    )


    intro_frame = add_overlay(
        raw_frame,
        controller=controller,
        step=0,
        mode=initial_info["mode"],
        scale=initial_info["scale"],
        goal_distance=
            initial_info["goal_distance"],
        vessel_distance=
            initial_info["vessel_distance"],
        minimum_clearance=
            initial_info["vessel_distance"],
        predicted_clearance=
            initial_info[
                "predicted_clearance"
            ],
        message=
            "Controller initialized"
    )


    write_repeated(
        writer,
        intro_frame,
        FPS * INTRO_SECONDS
    )


    # ========================================================
    # SIMULATION
    # ========================================================

    for step in range(100):

        previous_position = (
            obs["achieved_goal"].copy()
        )


        info = make_action(
            env,
            obs,
            controller,
            vessel
        )


        action = (
            info["action"].copy()
        )


        mode = (
            info["mode"]
        )


        # ----------------------------------------------------
        # Select uncertainty
        # ----------------------------------------------------

        if stress:

            if mode == "COARSE":

                noise_std = (
                    STRESS_COARSE_NOISE_STD
                )

            else:

                noise_std = (
                    FINE_NOISE_STD
                )

        else:

            noise_std = 0.0


        # ----------------------------------------------------
        # Apply exact seeded noise
        # ----------------------------------------------------

        if (
            rng is not None
            and noise_std > 0
        ):

            action[:3] += rng.normal(
                loc=0.0,
                scale=noise_std,
                size=3
            )


            action[:3] = np.clip(
                action[:3],
                -1.0,
                1.0
            )


        # ----------------------------------------------------
        # Mode switch pause
        # ----------------------------------------------------

        if (
            previous_mode is not None
            and mode != previous_mode
        ):

            raw_frame = (
                capture_simulation_frame(
                    start,
                    target
                )
            )


            switch_frame = add_overlay(
                raw_frame,
                controller=controller,
                step=step,
                mode=mode,
                scale=info["scale"],
                goal_distance=
                    info["goal_distance"],
                vessel_distance=
                    info["vessel_distance"],
                minimum_clearance=
                    minimum_clearance,
                predicted_clearance=
                    info[
                        "predicted_clearance"
                    ],
                message=
                    f"SWITCH TO {mode} CONTROL",
                noise_std=noise_std
            )


            write_repeated(
                writer,
                switch_frame,
                FPS * MODE_SWITCH_SECONDS
            )


        previous_mode = mode


        # ----------------------------------------------------
        # Execute
        # ----------------------------------------------------

        obs, reward, done, env_info = (
            env.step(action)
        )


        current_position = (
            obs["achieved_goal"].copy()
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


        # ----------------------------------------------------
        # Draw trajectory segment in world
        # ----------------------------------------------------

        if mode == "FINE":

            line_color = [
                0.1,
                0.9,
                0.3
            ]

        else:

            line_color = [
                1.0,
                0.65,
                0.0
            ]


        p.addUserDebugLine(
            previous_position.tolist(),
            current_position.tolist(),
            lineColorRGB=line_color,
            lineWidth=4,
            lifeTime=0
        )


        # ----------------------------------------------------
        # Capture
        # ----------------------------------------------------

        raw_frame = (
            capture_simulation_frame(
                start,
                target
            )
        )


        frame = add_overlay(
            raw_frame,
            controller=controller,
            step=step + 1,
            mode=mode,
            scale=info["scale"],
            goal_distance=
                np.linalg.norm(
                    obs["desired_goal"]
                    - obs["achieved_goal"]
                ),
            vessel_distance=
                np.linalg.norm(
                    obs["achieved_goal"]
                    - vessel
                ),
            minimum_clearance=
                minimum_clearance,
            predicted_clearance=
                info[
                    "predicted_clearance"
                ],
            noise_std=noise_std
        )


        write_repeated(
            writer,
            frame,
            FRAMES_PER_STEP
        )


        # ----------------------------------------------------
        # Success
        # ----------------------------------------------------

        if env_info["is_success"]:

            violation = (
                minimum_clearance
                < DANGER_RADIUS
            )


            final_frame = add_overlay(
                raw_frame,
                controller=controller,
                step=step + 1,
                mode=mode,
                scale=info["scale"],
                goal_distance=
                    np.linalg.norm(
                        obs["desired_goal"]
                        - obs["achieved_goal"]
                    ),
                vessel_distance=
                    np.linalg.norm(
                        obs["achieved_goal"]
                        - vessel
                    ),
                minimum_clearance=
                    minimum_clearance,
                predicted_clearance=
                    info[
                        "predicted_clearance"
                    ],
                success=True,
                violation=violation,
                noise_std=noise_std
            )


            write_repeated(
                writer,
                final_frame,
                FPS * FINAL_SECONDS
            )


            print(
                f"SUCCESS | "
                f"steps={step + 1} | "
                f"clearance="
                f"{minimum_clearance:.5f} | "
                f"violation={violation}"
            )


            break


    writer.close()

    env.close()

    del env

    gc.collect()


    print(
        f"Saved: {output_path}"
    )


# ============================================================
# MAIN
# ============================================================

print("\n")
print("=" * 70)
print(" DETAILED MEDICAL ROBOTICS PRESENTATION VIDEO")
print("=" * 70)


# ============================================================
# PART 1
# DETERMINISTIC CONTROLLER EXPLANATIONS
# ============================================================

# Use the same geometry for all three.
DEMO_TASK_SEED = 10012


record_run(
    controller="uniform",
    filename=
        "01_uniform_fine_detailed.mp4",
    task_seed=DEMO_TASK_SEED,
    stress=False
)


record_run(
    controller="goal",
    filename=
        "02_goal_aware_detailed.mp4",
    task_seed=DEMO_TASK_SEED,
    stress=False
)


record_run(
    controller="risk",
    filename=
        "03_risk_aware_detailed.mp4",
    task_seed=DEMO_TASK_SEED,
    stress=False
)


# ============================================================
# PART 2
# HELD-OUT STRESS CASE
#
# Trial 73:
# task seed 10072
# noise seed 20072
#
# Final experiment:
#
# Goal-aware minimum clearance:
# 0.04976  -> VIOLATION
#
# Risk-aware minimum clearance:
# 0.06393  -> SAFE
# ============================================================

TRIAL73_TASK_SEED = 10072
TRIAL73_NOISE_SEED = 20072


record_run(
    controller="goal",
    filename=
        "04_trial73_goal_stress_FAILURE.mp4",
    task_seed=TRIAL73_TASK_SEED,
    noise_seed=TRIAL73_NOISE_SEED,
    stress=True
)


record_run(
    controller="risk",
    filename=
        "05_trial73_risk_stress_SAFE.mp4",
    task_seed=TRIAL73_TASK_SEED,
    noise_seed=TRIAL73_NOISE_SEED,
    stress=True
)


print("\n")
print("=" * 70)
print(" ALL DETAILED VIDEOS COMPLETE")
print("=" * 70)

print(
    f"Saved in: {OUTPUT_DIR}"
)

print()
