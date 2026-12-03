import csv
import gc
import os
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

NUM_TRIALS = 20
MAX_STEPS = 100
BASE_SEED = 3000

OUTPUT_FILE = "project/risk_sweep_results.csv"

CONTROLLERS = [
    "uniform",
    "goal",
    "risk"
]


# ============================================================
# CONTROL SETTINGS
# ============================================================

FINE_SCALE = 0.30
COARSE_SCALE = 0.60

GOAL_FINE_DISTANCE = 0.15


# ============================================================
# CRITICAL ANATOMY
# ============================================================

# Nominal straight-line trajectory passes this far from vessel.
VESSEL_OFFSET = 0.08

# Entering this radius counts as a safety violation.
DANGER_RADIUS = 0.06

# Predictive risk-aware controller switches to fine control
# before a coarse action enters this larger warning region.
RISK_RADIUS = 0.11


# ============================================================
# UNCERTAINTY SWEEP
# ============================================================

# External disturbance applied to fine control.
FINE_NOISE_STD = 0.02

# We systematically increase uncertainty during coarse control.
COARSE_NOISE_LEVELS = [
    0.02,
    0.06,
    0.10,
    0.14,
    0.18
]


# ============================================================
# GEOMETRY
# ============================================================

def make_perpendicular(direction):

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


def create_vessel(start, target):

    trajectory = target - start

    direction = (
        trajectory
        / np.linalg.norm(trajectory)
    )

    midpoint = (
        start + target
    ) / 2.0

    perpendicular = make_perpendicular(
        direction
    )

    vessel = (
        midpoint
        + perpendicular * VESSEL_OFFSET
    )

    return vessel


# ============================================================
# CONTINUOUS SEGMENT CLEARANCE
# ============================================================

def segment_point_distance(
    a,
    b,
    point
):

    ab = b - a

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
            "Unknown controller"
        )


    delta_pos *= scale


    action = np.array([
        delta_pos[0],
        delta_pos[1],
        delta_pos[2],
        0.0,
        0.0
    ])


    return action, mode


# ============================================================
# RUN ONE TRIAL
# ============================================================

def run_trial(
    env,
    controller,
    task_seed,
    noise_seed,
    coarse_noise_std
):

    # --------------------------------------------------------
    # IDENTICAL TASK GEOMETRY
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

    vessel = create_vessel(
        start,
        target
    )


    # --------------------------------------------------------
    # RANDOM DISTURBANCE GENERATOR
    # --------------------------------------------------------

    rng = np.random.RandomState(
        noise_seed
    )


    minimum_clearance = float(
        "inf"
    )

    success = False

    fine_steps = 0
    coarse_steps = 0


    # ========================================================
    # CONTROL LOOP
    # ========================================================

    for step in range(MAX_STEPS):

        previous_position = (
            obs["achieved_goal"].copy()
        )


        action, mode = make_action(
            env,
            obs,
            controller,
            vessel
        )


        # ----------------------------------------------------
        # SELECT UNCERTAINTY
        # ----------------------------------------------------

        if mode == "COARSE":

            noise_std = (
                coarse_noise_std
            )

            coarse_steps += 1

        else:

            noise_std = (
                FINE_NOISE_STD
            )

            fine_steps += 1


        # ----------------------------------------------------
        # ADD EXECUTION UNCERTAINTY
        # ----------------------------------------------------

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
        # EXECUTE
        # ----------------------------------------------------

        obs, reward, done, info = (
            env.step(action)
        )


        current_position = (
            obs["achieved_goal"].copy()
        )


        # ----------------------------------------------------
        # SAFETY MEASUREMENT
        # ----------------------------------------------------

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
        # SUCCESS
        # ----------------------------------------------------

        if info["is_success"]:

            success = True

            steps_used = (
                step + 1
            )

            break


    else:

        steps_used = MAX_STEPS


    final_error = np.linalg.norm(
        obs["desired_goal"]
        - obs["achieved_goal"]
    )


    violation = (
        minimum_clearance
        < DANGER_RADIUS
    )


    return {
        "success": success,
        "steps": steps_used,
        "clearance": minimum_clearance,
        "violation": violation,
        "final_error": final_error,
        "fine_steps": fine_steps,
        "coarse_steps": coarse_steps
    }


# ============================================================
# CSV SETUP
# ============================================================

fieldnames = [
    "coarse_noise_std",
    "trial",
    "task_seed",
    "noise_seed",
    "controller",
    "success",
    "steps",
    "minimum_clearance",
    "violation",
    "final_error",
    "fine_steps",
    "coarse_steps"
]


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
# EXPERIMENT
# ============================================================

print("\n================================================")
print(" RISK / UNCERTAINTY SWEEP")
print("================================================")

print(
    f"Trials per condition: "
    f"{NUM_TRIALS}"
)

print(
    f"Controllers:          "
    f"{CONTROLLERS}"
)

print(
    f"Fine noise:           "
    f"{FINE_NOISE_STD}"
)

print(
    f"Coarse noise levels:  "
    f"{COARSE_NOISE_LEVELS}"
)

print(
    f"Danger radius:        "
    f"{DANGER_RADIUS}"
)

print(
    f"Risk radius:          "
    f"{RISK_RADIUS}"
)

print(
    "================================================\n"
)


# ============================================================
# LOOP OVER UNCERTAINTY LEVELS
# ============================================================

for coarse_noise_std in COARSE_NOISE_LEVELS:

    print(
        "\n################################################"
    )

    print(
        f" COARSE NOISE = "
        f"{coarse_noise_std:.2f}"
    )

    print(
        "################################################\n"
    )


    # Fresh environment for each uncertainty condition.
    env = NeedleReach(
        render_mode=None
    )


    condition_results = {
        name: []
        for name in CONTROLLERS
    }


    for trial in range(NUM_TRIALS):

        task_seed = (
            BASE_SEED + trial
        )

        noise_seed = (
            7000 + trial
        )


        print(
            f"Trial {trial + 1:02d}",
            end=" | "
        )


        for controller in CONTROLLERS:

            result = run_trial(
                env,
                controller,
                task_seed,
                noise_seed,
                coarse_noise_std
            )


            condition_results[
                controller
            ].append(result)


            # -----------------------------------------------
            # SAVE IMMEDIATELY
            # -----------------------------------------------

            row = {
                "coarse_noise_std":
                    coarse_noise_std,

                "trial":
                    trial + 1,

                "task_seed":
                    task_seed,

                "noise_seed":
                    noise_seed,

                "controller":
                    controller,

                "success":
                    result["success"],

                "steps":
                    result["steps"],

                "minimum_clearance":
                    result["clearance"],

                "violation":
                    result["violation"],

                "final_error":
                    result["final_error"],

                "fine_steps":
                    result["fine_steps"],

                "coarse_steps":
                    result["coarse_steps"]
            }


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
                f"{controller}:"
                f"S{int(result['success'])} "
                f"N{result['steps']:02d} "
                f"C{result['clearance']:.3f} "
                f"V{int(result['violation'])}",
                end=" | "
            )


        print()


    # ========================================================
    # CONDITION SUMMARY
    # ========================================================

    print(
        "\n---------------- CONDITION SUMMARY ----------------"
    )


    for controller in CONTROLLERS:

        results = (
            condition_results[
                controller
            ]
        )


        success_rate = np.mean([
            r["success"]
            for r in results
        ]) * 100


        mean_steps = np.mean([
            r["steps"]
            for r in results
        ])


        mean_clearance = np.mean([
            r["clearance"]
            for r in results
        ])


        violation_rate = np.mean([
            r["violation"]
            for r in results
        ]) * 100


        mean_error = np.mean([
            r["final_error"]
            for r in results
        ])


        mean_fine = np.mean([
            r["fine_steps"]
            for r in results
        ])


        mean_coarse = np.mean([
            r["coarse_steps"]
            for r in results
        ])


        print(
            f"\n{controller.upper()}"
        )

        print(
            f"  Success:       "
            f"{success_rate:.1f}%"
        )

        print(
            f"  Steps:         "
            f"{mean_steps:.2f}"
        )

        print(
            f"  Clearance:     "
            f"{mean_clearance:.4f}"
        )

        print(
            f"  Violations:    "
            f"{violation_rate:.1f}%"
        )

        print(
            f"  Final error:   "
            f"{mean_error:.4f}"
        )

        print(
            f"  Fine steps:    "
            f"{mean_fine:.2f}"
        )

        print(
            f"  Coarse steps:  "
            f"{mean_coarse:.2f}"
        )


    # ========================================================
    # CLEAN UP THIS CONDITION
    # ========================================================

    env.close()

    del env

    gc.collect()


# ============================================================
# FINISHED
# ============================================================

print("\n================================================")
print(" SWEEP COMPLETE")
print("================================================")

print(
    f"Results saved to:"
    f" {OUTPUT_FILE}"
)

print(
    "================================================\n"
)
