import csv
import gc
import os
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# FINAL CONFIRMATORY EXPERIMENT
# ============================================================

NUM_TRIALS = 100
BATCH_SIZE = 20
MAX_STEPS = 100

BASE_TASK_SEED = 10000
BASE_NOISE_SEED = 20000

OUTPUT_FILE = "project/final_results.csv"

CONTROLLERS = [
    "uniform",
    "goal",
    "risk"
]


# ============================================================
# FROZEN CONTROL PARAMETERS
# ============================================================

FINE_SCALE = 0.30
COARSE_SCALE = 0.60

GOAL_FINE_DISTANCE = 0.15


# ============================================================
# FROZEN CRITICAL-ANATOMY PARAMETERS
# ============================================================

VESSEL_OFFSET = 0.08
DANGER_RADIUS = 0.06
RISK_RADIUS = 0.11


# ============================================================
# UNCERTAINTY REGIMES
# ============================================================

FINE_NOISE_STD = 0.02

REGIMES = {
    "equal": 0.02,
    "stress": 0.18
}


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
        return np.array([0.0, 1.0, 0.0])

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

    return (
        midpoint
        + perpendicular * VESSEL_OFFSET
    )


# ============================================================
# CONTINUOUS CLEARANCE
# ============================================================

def segment_point_distance(a, b, point):

    ab = b - a

    denominator = np.dot(ab, ab)

    if denominator < 1e-12:
        return np.linalg.norm(point - a)

    t = (
        np.dot(point - a, ab)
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

    current = obs["achieved_goal"].copy()
    target = obs["desired_goal"].copy()

    error = target - current

    goal_distance = np.linalg.norm(error)

    vessel_distance = np.linalg.norm(
        current - vessel
    )

    delta_pos = error / 0.01

    if np.abs(delta_pos).max() > 1:
        delta_pos /= np.abs(delta_pos).max()


    # --------------------------------------------------------
    # 1. UNIFORM FINE
    # --------------------------------------------------------

    if controller == "uniform":

        scale = FINE_SCALE
        mode = "FINE"


    # --------------------------------------------------------
    # 2. GOAL-AWARE ADAPTIVE
    # --------------------------------------------------------

    elif controller == "goal":

        if goal_distance < GOAL_FINE_DISTANCE:

            scale = FINE_SCALE
            mode = "FINE"

        else:

            scale = COARSE_SCALE
            mode = "COARSE"


    # --------------------------------------------------------
    # 3. PREDICTIVE RISK-AWARE ADAPTIVE
    # --------------------------------------------------------

    elif controller == "risk":

        # Predict next coarse movement.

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

        # Fine precision if next coarse move is risky,
        # if already near anatomy,
        # or if near final target.

        if (
            predicted_clearance < RISK_RADIUS
            or vessel_distance < RISK_RADIUS
            or goal_distance < GOAL_FINE_DISTANCE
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
    # IDENTICAL TASK FOR ALL CONTROLLERS
    # --------------------------------------------------------

    np.random.seed(task_seed)

    obs = env.reset()

    start = obs["achieved_goal"].copy()
    target = obs["desired_goal"].copy()

    initial_distance = np.linalg.norm(
        target - start
    )

    vessel = create_vessel(
        start,
        target
    )


    # --------------------------------------------------------
    # IDENTICAL RANDOM-NOISE SEQUENCE SEED
    # --------------------------------------------------------

    rng = np.random.RandomState(
        noise_seed
    )


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    minimum_clearance = float("inf")

    fine_steps = 0
    coarse_steps = 0

    success = False

    path_length = 0.0

    previous_position = start.copy()


    # ========================================================
    # CONTROL LOOP
    # ========================================================

    for step in range(MAX_STEPS):

        action, mode = make_action(
            env,
            obs,
            controller,
            vessel
        )


        # ----------------------------------------------------
        # PRECISION-DEPENDENT UNCERTAINTY
        # ----------------------------------------------------

        if mode == "COARSE":

            noise_std = coarse_noise_std
            coarse_steps += 1

        else:

            noise_std = FINE_NOISE_STD
            fine_steps += 1


        # ----------------------------------------------------
        # EXECUTION DISTURBANCE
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

        obs, reward, done, info = env.step(
            action
        )

        current_position = (
            obs["achieved_goal"].copy()
        )


        # ----------------------------------------------------
        # PATH LENGTH
        # ----------------------------------------------------

        movement = np.linalg.norm(
            current_position
            - previous_position
        )

        path_length += movement


        # ----------------------------------------------------
        # CONTINUOUS SAFETY CLEARANCE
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


        previous_position = (
            current_position.copy()
        )


        # ----------------------------------------------------
        # SUCCESS
        # ----------------------------------------------------

        if info["is_success"]:

            success = True
            steps_used = step + 1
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
        "initial_distance": initial_distance,
        "minimum_clearance": minimum_clearance,
        "violation": violation,
        "final_error": final_error,
        "path_length": path_length,
        "fine_steps": fine_steps,
        "coarse_steps": coarse_steps
    }


# ============================================================
# CSV
# ============================================================

fieldnames = [
    "regime",
    "coarse_noise_std",
    "trial",
    "task_seed",
    "noise_seed",
    "controller",
    "success",
    "steps",
    "initial_distance",
    "minimum_clearance",
    "violation",
    "final_error",
    "path_length",
    "fine_steps",
    "coarse_steps"
]


if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)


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
# START
# ============================================================

print("\n====================================================")
print(" FINAL CONFIRMATORY EXPERIMENT")
print("====================================================")

print(f"Trials/regime:       {NUM_TRIALS}")
print(f"Batch size:          {BATCH_SIZE}")
print(f"Controllers:         {CONTROLLERS}")

print(f"Fine scale:          {FINE_SCALE}")
print(f"Coarse scale:        {COARSE_SCALE}")

print(f"Vessel offset:       {VESSEL_OFFSET}")
print(f"Danger radius:       {DANGER_RADIUS}")
print(f"Risk radius:         {RISK_RADIUS}")

print(f"Fine noise:          {FINE_NOISE_STD}")
print(f"Regimes:             {REGIMES}")

print(f"Output:              {OUTPUT_FILE}")

print("====================================================\n")


# ============================================================
# REGIME LOOP
# ============================================================

for regime_name, coarse_noise_std in REGIMES.items():

    print("\n####################################################")
    print(f" REGIME: {regime_name.upper()}")
    print(f" COARSE NOISE: {coarse_noise_std}")
    print("####################################################")


    # ========================================================
    # BATCH LOOP
    # ========================================================

    for batch_start in range(
        0,
        NUM_TRIALS,
        BATCH_SIZE
    ):

        batch_end = min(
            batch_start + BATCH_SIZE,
            NUM_TRIALS
        )

        print(
            f"\n--- Trials "
            f"{batch_start + 1}-{batch_end} ---"
        )


        # Fresh simulator every batch.
        env = NeedleReach(
            render_mode=None
        )


        # ====================================================
        # TRIAL LOOP
        # ====================================================

        for trial in range(
            batch_start,
            batch_end
        ):

            task_seed = (
                BASE_TASK_SEED
                + trial
            )

            noise_seed = (
                BASE_NOISE_SEED
                + trial
            )


            print(
                f"Trial {trial + 1:03d}",
                end=" | "
            )


            # ================================================
            # CONTROLLER LOOP
            # ================================================

            for controller in CONTROLLERS:

                result = run_trial(
                    env,
                    controller,
                    task_seed,
                    noise_seed,
                    coarse_noise_std
                )


                row = {
                    "regime":
                        regime_name,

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

                    "initial_distance":
                        result["initial_distance"],

                    "minimum_clearance":
                        result["minimum_clearance"],

                    "violation":
                        result["violation"],

                    "final_error":
                        result["final_error"],

                    "path_length":
                        result["path_length"],

                    "fine_steps":
                        result["fine_steps"],

                    "coarse_steps":
                        result["coarse_steps"]
                }


                # --------------------------------------------
                # CHECKPOINT IMMEDIATELY
                # --------------------------------------------

                with open(
                    OUTPUT_FILE,
                    "a",
                    newline=""
                ) as f:

                    writer = csv.DictWriter(
                        f,
                        fieldnames=fieldnames
                    )

                    writer.writerow(row)


                print(
                    f"{controller}:"
                    f"S{int(result['success'])} "
                    f"N{result['steps']:02d} "
                    f"C{result['minimum_clearance']:.3f} "
                    f"V{int(result['violation'])}",
                    end=" | "
                )


            print()


        # ====================================================
        # CLEAN UP BATCH
        # ====================================================

        env.close()
        del env

        gc.collect()

        print(
            f"Saved through trial "
            f"{batch_end} "
            f"of {regime_name}."
        )


# ============================================================
# FINISHED
# ============================================================

print("\n====================================================")
print(" FINAL DATA COLLECTION COMPLETE")
print("====================================================")

print(
    f"Results saved to: "
    f"{OUTPUT_FILE}"
)

print("====================================================\n")
