import csv
import gc
import os
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# DYNAMIC EVADE DIAGNOSTIC EXPERIMENT
#
# Five paired controllers:
#
# 1. uniform : FINE everywhere
# 2. goal    : COARSE / FINE based on goal distance
# 3. risk    : COARSE / FINE based on predicted anatomy risk
# 4. hold    : COARSE / FINE / HOLD
# 5. evade   : COARSE / FINE / HOLD / EVADE
#
# Diagnostic design:
#
# 3 amplitudes x 10 trials x 5 controllers = 150 runs
#
# All controllers receive identical task seeds and anatomy
# phases within each paired trial.
# ============================================================


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

NUM_TRIALS = 10
MAX_STEPS = 100

BASE_TASK_SEED = 30000
BASE_PHASE_SEED = 40000

OUTPUT_FILE = "project/dynamic_evade_results.csv"


CONTROLLERS = [
    "uniform",
    "goal",
    "risk",
    "hold",
    "evade"
]


MOTION_AMPLITUDES = [
    0.00,
    0.02,
    0.04
]


# ============================================================
# CONTROL PARAMETERS
# ============================================================

FINE_SCALE = 0.30
COARSE_SCALE = 0.60
EVADE_SCALE = 0.25

GOAL_FINE_DISTANCE = 0.15


# ============================================================
# ANATOMY PARAMETERS
# ============================================================

VESSEL_OFFSET = 0.08

DANGER_RADIUS = 0.06
RISK_RADIUS = 0.11

MOTION_PERIOD_STEPS = 24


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
# DYNAMIC ANATOMY MODEL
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
# Both robot and anatomy may move during a control interval.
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
# PREDICT ROBOT POSITION FOR GOAL-DIRECTED ACTION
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
# CREATE ACTION FROM A WORLD DIRECTION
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
# PREDICT POSITION FROM A SURROL ACTION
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
# CONTROLLER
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


    # --------------------------------------------------------
    # Goal information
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
    # PREDICT COARSE MOVEMENT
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
    # PREDICT FINE MOVEMENT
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
    # EVADE moves directly away from the predicted anatomy
    # position at the next control cycle.
    # ========================================================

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
            current
            - anatomy_now
        )
    )


    # ========================================================
    # CONTROLLER 1
    # UNIFORM FINE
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
    # CONTROLLER 2
    # GOAL-AWARE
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
    # CONTROLLER 3
    # DYNAMIC RISK-AWARE
    #
    # Detect risk and reduce action scale.
    # No HOLD or EVADE capability.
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
    # CONTROLLER 4
    # DYNAMIC RISK + HOLD
    #
    # This intentionally preserves our previous HOLD logic so
    # that the comparison remains a proper ablation.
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
    # CONTROLLER 5
    # DYNAMIC RISK + HOLD + EVADE
    # ========================================================

    elif controller == "evade":

        # ----------------------------------------------------
        # Low-risk region:
        # use coarse movement.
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
        # Coarse is undesirable, but fine forward movement
        # remains outside the danger zone.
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
        # Forward movement is unsafe, but remaining still
        # stays outside the danger zone.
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
        # Move spatially away from the anatomy.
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
# RUN ONE PAIRED TRIAL
# ============================================================

def run_trial(
    env,
    controller,
    task_seed,
    phase,
    amplitude
):

    # --------------------------------------------------------
    # Reset to identical SurRoL task for each controller.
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


    initial_distance = np.linalg.norm(
        target
        - start
    )


    # ========================================================
    # BUILD ANATOMY GEOMETRY
    # ========================================================

    trajectory = (
        target
        - start
    )


    trajectory_direction = normalize(
        trajectory
    )


    midpoint = (
        start
        + target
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
            decision[
                "mode"
            ]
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
        # ROBOT BEFORE
        # ----------------------------------------------------

        robot_before = (
            obs[
                "achieved_goal"
            ].copy()
        )


        # ----------------------------------------------------
        # EXECUTE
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


        # ----------------------------------------------------
        # PATH LENGTH
        # ----------------------------------------------------

        movement = np.linalg.norm(
            robot_after
            - robot_before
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

    final_error = np.linalg.norm(
        obs["desired_goal"]
        - obs["achieved_goal"]
    )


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

fieldnames = [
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
# CREATE CLEAN OUTPUT FILE
# ============================================================

if os.path.exists(
    OUTPUT_FILE
):

    os.remove(
        OUTPUT_FILE
    )


with open(
    OUTPUT_FILE,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()


# ============================================================
# EXPERIMENT HEADER
# ============================================================

print("\n")
print("=" * 76)
print(" DYNAMIC EVADE DIAGNOSTIC EXPERIMENT")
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


expected_runs = (
    len(MOTION_AMPLITUDES)
    * NUM_TRIALS
    * len(CONTROLLERS)
)


print(
    f"Expected runs: "
    f"{expected_runs}"
)


print("=" * 76)


# ============================================================
# AMPLITUDE LOOP
# ============================================================

for amplitude in MOTION_AMPLITUDES:

    print("\n")
    print("#" * 76)


    print(
        f" MOTION AMPLITUDE = "
        f"{amplitude:.2f}"
    )


    print("#" * 76)


    # --------------------------------------------------------
    # One environment for this amplitude.
    # Each trial/controller still resets it using the
    # appropriate paired task seed.
    # --------------------------------------------------------

    env = NeedleReach(
        render_mode=None
    )


    condition_results = {
        controller: []
        for controller
        in CONTROLLERS
    }


    # ========================================================
    # TRIAL LOOP
    # ========================================================

    for trial in range(
        NUM_TRIALS
    ):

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
            f"{trial + 1:02d} "
            f"| Phase "
            f"{phase:.3f}"
        )


        # ====================================================
        # CONTROLLER LOOP
        # ====================================================

        for controller_name in CONTROLLERS:

            result = run_trial(
                env,
                controller_name,
                task_seed,
                phase,
                amplitude
            )


            condition_results[
                controller_name
            ].append(
                result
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
            # Save every run immediately.
            # ------------------------------------------------

            with open(
                OUTPUT_FILE,
                "a",
                newline=""
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=fieldnames
                )

                writer.writerow(
                    row
                )


            print(
                f"  "
                f"{controller_name:7s} | "
                f"S={int(result['success'])} | "
                f"Cycles={result['total_cycles']:02d} | "
                f"Move={result['movement_steps']:02d} | "
                f"Hold={result['hold_steps']:02d} | "
                f"Evade={result['evade_steps']:02d} | "
                f"Clr={result['minimum_clearance']:.4f} | "
                f"V={int(result['violation'])}"
            )


    # ========================================================
    # CONDITION SUMMARY
    # ========================================================

    print("\n")
    print("-" * 76)


    print(
        f" SUMMARY - AMPLITUDE "
        f"{amplitude:.2f}"
    )


    print("-" * 76)


    for controller_name in CONTROLLERS:

        results = (
            condition_results[
                controller_name
            ]
        )


        success_rate = (
            np.mean([
                r["success"]
                for r in results
            ])
            * 100
        )


        violation_rate = (
            np.mean([
                r["violation"]
                for r in results
            ])
            * 100
        )


        mean_cycles = np.mean([
            r["total_cycles"]
            for r in results
        ])


        mean_movement = np.mean([
            r["movement_steps"]
            for r in results
        ])


        mean_hold = np.mean([
            r["hold_steps"]
            for r in results
        ])


        mean_evade = np.mean([
            r["evade_steps"]
            for r in results
        ])


        mean_clearance = np.mean([
            r["minimum_clearance"]
            for r in results
        ])


        mean_error = np.mean([
            r["final_error"]
            for r in results
        ])


        mean_path = np.mean([
            r["path_length"]
            for r in results
        ])


        mean_switches = np.mean([
            r["mode_switches"]
            for r in results
        ])


        print(
            f"\n"
            f"{controller_name.upper()}"
        )


        print(
            f"  Success rate:        "
            f"{success_rate:.1f}%"
        )


        print(
            f"  Violation rate:      "
            f"{violation_rate:.1f}%"
        )


        print(
            f"  Mean total cycles:   "
            f"{mean_cycles:.2f}"
        )


        print(
            f"  Mean movement steps: "
            f"{mean_movement:.2f}"
        )


        print(
            f"  Mean HOLD cycles:    "
            f"{mean_hold:.2f}"
        )


        print(
            f"  Mean EVADE steps:    "
            f"{mean_evade:.2f}"
        )


        print(
            f"  Mean mode switches:  "
            f"{mean_switches:.2f}"
        )


        print(
            f"  Mean clearance:      "
            f"{mean_clearance:.4f}"
        )


        print(
            f"  Mean final error:    "
            f"{mean_error:.4f}"
        )


        print(
            f"  Mean path length:    "
            f"{mean_path:.4f}"
        )


    # ========================================================
    # CLEANUP
    # ========================================================

    env.close()

    del env

    gc.collect()


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 76)
print(" DYNAMIC EVADE DIAGNOSTIC COMPLETE")
print("=" * 76)


print(
    f"Results saved to: "
    f"{OUTPUT_FILE}"
)


print(
    f"Expected data rows: "
    f"{expected_runs}"
)


print("=" * 76)
