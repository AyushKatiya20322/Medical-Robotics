import csv
import gc
import os
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# FINAL HELD-OUT DYNAMIC ANATOMY EXPERIMENT
#
# Crash-resistant / checkpointed version
#
# Controllers:
#   1. uniform : FINE everywhere
#   2. goal    : COARSE / FINE based on goal distance
#   3. risk    : COARSE / FINE based on predicted anatomy risk
#   4. hold    : COARSE / FINE / HOLD
#   5. evade   : COARSE / FINE / HOLD / EVADE
#
# Final held-out design:
#
#   2 anatomy conditions
#   x 100 paired trials
#   x 5 controllers
#   = 1000 total runs
#
# Existing CSV rows are automatically detected and skipped.
# ============================================================


# ============================================================
# FINAL EXPERIMENT SETTINGS
# ============================================================

NUM_TRIALS = 100
MAX_STEPS = 100

# Fresh held-out seeds
BASE_TASK_SEED = 50000
BASE_PHASE_SEED = 60000

OUTPUT_FILE = "project/dynamic_final_results.csv"


CONTROLLERS = [
    "uniform",
    "goal",
    "risk",
    "hold",
    "evade"
]


# Final conditions
MOTION_AMPLITUDES = [
    0.00,
    0.04
]


# ============================================================
# FROZEN CONTROL PARAMETERS
# ============================================================

FINE_SCALE = 0.30
COARSE_SCALE = 0.60
EVADE_SCALE = 0.25

GOAL_FINE_DISTANCE = 0.15


# ============================================================
# FROZEN ANATOMY PARAMETERS
# ============================================================

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06
RISK_RADIUS = 0.11

MOTION_PERIOD_STEPS = 24


# ============================================================
# RESOURCE MANAGEMENT
#
# Recreate the SurRoL/PyBullet environment every five trials.
# ============================================================

RECYCLE_EVERY_TRIALS = 5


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

    norm = np.linalg.norm(perpendicular)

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

def anatomy_position(
    step,
    center,
    motion_direction,
    amplitude,
    phase
):

    angle = (
        2.0
        * np.pi
        * step
        / MOTION_PERIOD_STEPS
        + phase
    )

    displacement = (
        amplitude
        * np.sin(angle)
    )

    return (
        center
        + displacement
        * motion_direction
    )


# ============================================================
# CONTINUOUS MOVING-OBJECT CLEARANCE
#
# Robot and anatomy may both move during a control interval.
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
# PREDICT GOAL-DIRECTED ROBOT POSITION
# ============================================================

def predicted_robot_position(
    env,
    current,
    normalized_command,
    scale
):

    predicted_motion = (
        normalized_command
        * scale
        * 0.01
        * env.SCALING
    )

    return (
        current
        + predicted_motion
    )


# ============================================================
# CREATE SURROL ACTION FROM WORLD DIRECTION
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
# PREDICT POSITION FROM SURROL ACTION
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
# FIVE-CONTROLLER POLICY
# ============================================================

def controller_action(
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


    # --------------------------------------------------------
    # Normalized goal-directed command
    # --------------------------------------------------------

    delta_pos = (
        error / 0.01
    )

    if np.abs(delta_pos).max() > 1:

        delta_pos /= (
            np.abs(delta_pos).max()
        )


    # ========================================================
    # PREDICT COARSE
    # ========================================================

    coarse_position = (
        predicted_robot_position(
            env,
            current,
            delta_pos,
            COARSE_SCALE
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


    # ========================================================
    # PREDICT FINE
    # ========================================================

    fine_position = (
        predicted_robot_position(
            env,
            current,
            delta_pos,
            FINE_SCALE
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


    # ========================================================
    # PREDICT HOLD
    # ========================================================

    hold_clearance = (
        moving_segment_distance(
            current,
            current,
            anatomy_now,
            anatomy_next
        )
    )


    # ========================================================
    # PREDICT EVADE
    #
    # Move directly away from the predicted anatomy position.
    # ========================================================

    evade_direction = normalize(
        current - anatomy_next
    )

    evade_action = (
        action_from_direction(
            evade_direction,
            EVADE_SCALE
        )
    )

    evade_position = (
        predict_from_action(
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


    current_clearance = (
        np.linalg.norm(
            current - anatomy_now
        )
    )


    # ========================================================
    # CONTROLLER 1: UNIFORM FINE
    # ========================================================

    if controller == "uniform":

        mode = "FINE"

        action = (
            action_from_direction(
                error,
                FINE_SCALE
            )
        )


    # ========================================================
    # CONTROLLER 2: GOAL-AWARE
    # ========================================================

    elif controller == "goal":

        if (
            goal_distance
            < GOAL_FINE_DISTANCE
        ):

            mode = "FINE"

            action = (
                action_from_direction(
                    error,
                    FINE_SCALE
                )
            )

        else:

            mode = "COARSE"

            action = (
                action_from_direction(
                    error,
                    COARSE_SCALE
                )
            )


    # ========================================================
    # CONTROLLER 3: DYNAMIC RISK-AWARE
    #
    # Risk detection changes precision but does not HOLD
    # or EVADE.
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

            action = (
                action_from_direction(
                    error,
                    FINE_SCALE
                )
            )

        else:

            mode = "COARSE"

            action = (
                action_from_direction(
                    error,
                    COARSE_SCALE
                )
            )


    # ========================================================
    # CONTROLLER 4: RISK + HOLD
    #
    # Preserve previous frozen HOLD logic.
    # ========================================================

    elif controller == "hold":

        if (
            fine_clearance
            < DANGER_RADIUS
        ):

            mode = "HOLD"

            action = np.array([
                0.0,
                0.0,
                0.0,
                0.0,
                0.0
            ])

        elif (
            coarse_clearance
            < RISK_RADIUS

            or current_clearance
            < RISK_RADIUS

            or goal_distance
            < GOAL_FINE_DISTANCE
        ):

            mode = "FINE"

            action = (
                action_from_direction(
                    error,
                    FINE_SCALE
                )
            )

        else:

            mode = "COARSE"

            action = (
                action_from_direction(
                    error,
                    COARSE_SCALE
                )
            )


    # ========================================================
    # CONTROLLER 5: RISK + HOLD + EVADE
    # ========================================================

    elif controller == "evade":

        # ----------------------------------------------------
        # Low predicted risk:
        # use COARSE.
        # ----------------------------------------------------

        if (
            coarse_clearance
            >= RISK_RADIUS

            and current_clearance
            >= RISK_RADIUS

            and goal_distance
            >= GOAL_FINE_DISTANCE
        ):

            mode = "COARSE"

            action = (
                action_from_direction(
                    error,
                    COARSE_SCALE
                )
            )


        # ----------------------------------------------------
        # Coarse undesirable, but FINE remains outside
        # the danger region.
        # ----------------------------------------------------

        elif (
            fine_clearance
            >= DANGER_RADIUS
        ):

            mode = "FINE"

            action = (
                action_from_direction(
                    error,
                    FINE_SCALE
                )
            )


        # ----------------------------------------------------
        # Forward motion unsafe, but HOLD remains safe.
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Fine movement and HOLD are both predicted unsafe.
        # Use spatial avoidance.
        # ----------------------------------------------------

        else:

            mode = "EVADE"

            action = (
                evade_action
            )


    else:

        raise ValueError(
            f"Unknown controller: "
            f"{controller}"
        )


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
            evade_clearance
    }


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================

def run_trial(
    env,
    controller,
    task_seed,
    phase,
    amplitude
):

    # --------------------------------------------------------
    # Identical task configuration for paired controllers.
    # --------------------------------------------------------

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


    initial_distance = (
        np.linalg.norm(
            target - start
        )
    )


    # ========================================================
    # BUILD ANATOMY GEOMETRY
    # ========================================================

    trajectory = (
        target - start
    )

    trajectory_direction = normalize(
        trajectory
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


    # ========================================================
    # METRICS
    # ========================================================

    success = False
    violation = False

    minimum_clearance = float(
        "inf"
    )

    path_length = 0.0

    coarse_steps = 0
    fine_steps = 0
    hold_steps = 0
    evade_steps = 0

    mode_switches = 0
    previous_mode = None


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
                motion_direction,
                amplitude,
                phase
            )
        )

        anatomy_next = (
            anatomy_position(
                step + 1,
                anatomy_center,
                motion_direction,
                amplitude,
                phase
            )
        )


        decision = (
            controller_action(
                env,
                obs,
                controller,
                anatomy_now,
                anatomy_next
            )
        )

        mode = (
            decision["mode"]
        )


        # ----------------------------------------------------
        # MODE COUNTERS
        # ----------------------------------------------------

        if mode == "COARSE":

            coarse_steps += 1

        elif mode == "FINE":

            fine_steps += 1

        elif mode == "HOLD":

            hold_steps += 1

        elif mode == "EVADE":

            evade_steps += 1


        if (
            previous_mode is not None
            and mode != previous_mode
        ):

            mode_switches += 1


        previous_mode = mode


        # ----------------------------------------------------
        # ROBOT BEFORE ACTION
        # ----------------------------------------------------

        robot_before = (
            obs["achieved_goal"].copy()
        )


        # ----------------------------------------------------
        # EXECUTE
        # ----------------------------------------------------

        obs, reward, done, info = (
            env.step(
                decision["action"]
            )
        )


        robot_after = (
            obs["achieved_goal"].copy()
        )


        # ----------------------------------------------------
        # PATH LENGTH
        # ----------------------------------------------------

        movement = (
            np.linalg.norm(
                robot_after
                - robot_before
            )
        )

        path_length += movement


        # ----------------------------------------------------
        # CONTINUOUS DYNAMIC CLEARANCE
        # ----------------------------------------------------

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

            violation = True


        # ----------------------------------------------------
        # SUCCESS
        # ----------------------------------------------------

        if info["is_success"]:

            success = True

            total_cycles = (
                step + 1
            )

            break


    else:

        total_cycles = (
            MAX_STEPS
        )


    # ========================================================
    # FINAL METRICS
    # ========================================================

    final_error = (
        np.linalg.norm(
            obs["desired_goal"]
            - obs["achieved_goal"]
        )
    )


    # HOLD is not physical robot movement.
    movement_steps = (
        coarse_steps
        + fine_steps
        + evade_steps
    )


    return {
        "success":
            success,

        "total_cycles":
            total_cycles,

        "movement_steps":
            movement_steps,

        "coarse_steps":
            coarse_steps,

        "fine_steps":
            fine_steps,

        "hold_steps":
            hold_steps,

        "evade_steps":
            evade_steps,

        "mode_switches":
            mode_switches,

        "minimum_clearance":
            minimum_clearance,

        "violation":
            violation,

        "initial_distance":
            initial_distance,

        "final_error":
            final_error,

        "path_length":
            path_length
    }


# ============================================================
# CSV STRUCTURE
# ============================================================

FIELDNAMES = [
    "amplitude",
    "trial",
    "task_seed",
    "phase_seed",
    "phase",
    "controller",
    "success",
    "total_cycles",
    "movement_steps",
    "coarse_steps",
    "fine_steps",
    "hold_steps",
    "evade_steps",
    "mode_switches",
    "minimum_clearance",
    "violation",
    "initial_distance",
    "final_error",
    "path_length"
]


# ============================================================
# LOAD EXISTING CHECKPOINT
# ============================================================

completed_runs = set()


if os.path.exists(
    OUTPUT_FILE
):

    print("\n")
    print("=" * 76)
    print(" EXISTING CHECKPOINT FOUND")
    print("=" * 76)


    with open(
        OUTPUT_FILE,
        "r",
        newline=""
    ) as f:

        reader = csv.DictReader(
            f
        )

        for row in reader:

            key = (
                float(
                    row["amplitude"]
                ),

                int(
                    row["trial"]
                ),

                row["controller"]
            )

            completed_runs.add(
                key
            )


    print(
        f"Completed runs loaded: "
        f"{len(completed_runs)}"
    )


else:

    print("\n")
    print("=" * 76)
    print(" NO CHECKPOINT FOUND")
    print("=" * 76)


    with open(
        OUTPUT_FILE,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()


# ============================================================
# EXPERIMENT HEADER
# ============================================================

expected_runs = (
    len(MOTION_AMPLITUDES)
    * NUM_TRIALS
    * len(CONTROLLERS)
)


print("\n")
print("=" * 76)
print(" FINAL HELD-OUT DYNAMIC ANATOMY EXPERIMENT")
print("=" * 76)

print(
    f"Trials per amplitude: "
    f"{NUM_TRIALS}"
)

print(
    f"Controllers: "
    f"{CONTROLLERS}"
)

print(
    f"Amplitudes: "
    f"{MOTION_AMPLITUDES}"
)

print(
    f"Motion period: "
    f"{MOTION_PERIOD_STEPS}"
)

print(
    f"Danger radius: "
    f"{DANGER_RADIUS}"
)

print(
    f"Risk radius: "
    f"{RISK_RADIUS}"
)

print(
    f"Evade scale: "
    f"{EVADE_SCALE}"
)

print(
    f"Recycle interval: "
    f"{RECYCLE_EVERY_TRIALS} trials"
)

print(
    f"Expected total runs: "
    f"{expected_runs}"
)

print(
    f"Already complete: "
    f"{len(completed_runs)}"
)

print(
    f"Remaining: "
    f"{expected_runs - len(completed_runs)}"
)

print("=" * 76)


# ============================================================
# MAIN EXPERIMENT
# ============================================================

new_runs_this_session = 0


for amplitude in MOTION_AMPLITUDES:

    print("\n")
    print("#" * 76)

    print(
        f" MOTION AMPLITUDE = "
        f"{amplitude:.2f}"
    )

    print("#" * 76)


    # --------------------------------------------------------
    # Create initial SurRoL environment for this amplitude.
    # --------------------------------------------------------

    env = NeedleReach(
        render_mode=None
    )


    # ========================================================
    # TRIAL LOOP
    # ========================================================

    for trial in range(
        NUM_TRIALS
    ):

        # ----------------------------------------------------
        # Periodically destroy/recreate SurRoL/PyBullet.
        #
        # trial is zero-indexed here:
        # 5 means we completed trials 1-5 and are about
        # to start trial 6.
        # ----------------------------------------------------

        if (
            trial > 0
            and trial
            % RECYCLE_EVERY_TRIALS
            == 0
        ):

            print("\n")
            print(
                "--- Recycling SurRoL environment ---"
            )

            try:

                env.close()

            except Exception as exc:

                print(
                    "Environment close warning:",
                    exc
                )


            del env

            gc.collect()


            env = NeedleReach(
                render_mode=None
            )


        task_seed = (
            BASE_TASK_SEED
            + trial
        )


        phase_seed = (
            BASE_PHASE_SEED
            + trial
        )


        phase_rng = (
            np.random.RandomState(
                phase_seed
            )
        )


        phase = phase_rng.uniform(
            0.0,
            2.0 * np.pi
        )


        print(
            f"\nTrial "
            f"{trial + 1:03d} "
            f"| Phase "
            f"{phase:.3f}"
        )


        # ====================================================
        # CONTROLLER LOOP
        # ====================================================

        for controller_name in CONTROLLERS:

            run_key = (
                float(
                    amplitude
                ),

                int(
                    trial + 1
                ),

                controller_name
            )


            # ------------------------------------------------
            # Skip completed runs.
            # ------------------------------------------------

            if (
                run_key
                in completed_runs
            ):

                print(
                    f"  "
                    f"{controller_name:7s} | "
                    f"COMPLETE - SKIPPING"
                )

                continue


            # ------------------------------------------------
            # Execute missing run.
            # ------------------------------------------------

            result = (
                run_trial(
                    env,
                    controller_name,
                    task_seed,
                    phase,
                    amplitude
                )
            )


            row = {
                "amplitude":
                    amplitude,

                "trial":
                    trial + 1,

                "task_seed":
                    task_seed,

                "phase_seed":
                    phase_seed,

                "phase":
                    phase,

                "controller":
                    controller_name,

                "success":
                    result[
                        "success"
                    ],

                "total_cycles":
                    result[
                        "total_cycles"
                    ],

                "movement_steps":
                    result[
                        "movement_steps"
                    ],

                "coarse_steps":
                    result[
                        "coarse_steps"
                    ],

                "fine_steps":
                    result[
                        "fine_steps"
                    ],

                "hold_steps":
                    result[
                        "hold_steps"
                    ],

                "evade_steps":
                    result[
                        "evade_steps"
                    ],

                "mode_switches":
                    result[
                        "mode_switches"
                    ],

                "minimum_clearance":
                    result[
                        "minimum_clearance"
                    ],

                "violation":
                    result[
                        "violation"
                    ],

                "initial_distance":
                    result[
                        "initial_distance"
                    ],

                "final_error":
                    result[
                        "final_error"
                    ],

                "path_length":
                    result[
                        "path_length"
                    ]
            }


            # ------------------------------------------------
            # WRITE IMMEDIATELY
            #
            # Each completed experiment is committed to disk
            # before proceeding to the next one.
            # ------------------------------------------------

            with open(
                OUTPUT_FILE,
                "a",
                newline=""
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=FIELDNAMES
                )

                writer.writerow(
                    row
                )

                f.flush()

                os.fsync(
                    f.fileno()
                )


            completed_runs.add(
                run_key
            )


            new_runs_this_session += 1


            print(
                f"  "
                f"{controller_name:7s} | "
                f"S={int(result['success'])} | "
                f"Cycles="
                f"{result['total_cycles']:03d} | "
                f"Move="
                f"{result['movement_steps']:03d} | "
                f"Hold="
                f"{result['hold_steps']:03d} | "
                f"Evade="
                f"{result['evade_steps']:03d} | "
                f"Clr="
                f"{result['minimum_clearance']:.4f} | "
                f"V="
                f"{int(result['violation'])}"
            )


    # ========================================================
    # CLEAN UP AMPLITUDE ENVIRONMENT
    # ========================================================

    try:

        env.close()

    except Exception as exc:

        print(
            "Final environment close warning:",
            exc
        )


    del env

    gc.collect()


# ============================================================
# FINAL COMPLETION STATUS
# ============================================================

print("\n")
print("=" * 76)
print(" FINAL HELD-OUT EXPERIMENT SESSION COMPLETE")
print("=" * 76)


print(
    f"New runs completed this session: "
    f"{new_runs_this_session}"
)


print(
    f"Total completed runs: "
    f"{len(completed_runs)}"
)


print(
    f"Expected total runs: "
    f"{expected_runs}"
)


remaining = (
    expected_runs
    - len(completed_runs)
)


print(
    f"Remaining runs: "
    f"{remaining}"
)


print(
    f"Results file: "
    f"{OUTPUT_FILE}"
)


if remaining == 0:

    print("\n")
    print(
        "ALL FINAL EXPERIMENTS COMPLETE."
    )

else:

    print("\n")
    print(
        "Experiment is incomplete."
    )

    print(
        "Run this same script again "
        "to resume from the checkpoint."
    )


print("=" * 76)
