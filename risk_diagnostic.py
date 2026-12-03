import gc
import numpy as np

from surrol.tasks.needle_reach import NeedleReach


# ============================================================
# SETTINGS
# ============================================================

NUM_TRIALS = 20
MAX_STEPS = 100
BASE_SEED = 2000

# Control precision / action size
COARSE_SCALE = 0.60
FINE_SCALE = 0.30

# Near the final target we always use fine control
GOAL_FINE_DISTANCE = 0.15

# ------------------------------------------------------------
# Critical anatomy geometry
# ------------------------------------------------------------

# The vessel is placed this far from the nominal straight-line
# trajectory.
VESSEL_OFFSET = 0.08

# Entering this distance from the vessel counts as a safety
# violation.
DANGER_RADIUS = 0.06

# The controller becomes cautious before reaching the actual
# danger boundary.
RISK_RADIUS = 0.14


# ------------------------------------------------------------
# Toy execution uncertainty
# ------------------------------------------------------------

# Coarse control is modeled as having more execution
# uncertainty than fine control.
COARSE_NOISE_STD = 0.08
FINE_NOISE_STD = 0.02


# ============================================================
# GEOMETRY FUNCTIONS
# ============================================================

def make_perpendicular(direction):
    """
    Produce a unit vector perpendicular to the start-goal
    direction in the XY plane.
    """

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
    """
    Place simulated critical anatomy near the midpoint of
    the nominal start-to-target trajectory.
    """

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
# CONTINUOUS SAFETY MEASUREMENT
# ============================================================

def segment_point_distance(a, b, point):
    """
    Minimum distance between the continuous movement segment
    a -> b and a point.

    We use this instead of checking only the robot positions.

    Therefore, if a large coarse action jumps from one side
    of the vessel to the other, we still detect how close the
    movement segment came to the vessel.
    """

    ab = b - a

    denominator = np.dot(ab, ab)

    if denominator < 1e-12:
        return np.linalg.norm(
            point - a
        )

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
    """
    Create an action for one of three controllers:

    uniform:
        fine control everywhere

    goal:
        coarse far from target,
        fine near target

    risk:
        coarse in safe space,
        fine when a predicted coarse movement approaches
        critical anatomy OR when close to the final target
    """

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

    # --------------------------------------------------------
    # Base direction toward target
    # --------------------------------------------------------

    delta_pos = (
        error / 0.01
    )

    if np.abs(delta_pos).max() > 1:

        delta_pos /= (
            np.abs(delta_pos).max()
        )


    # ========================================================
    # CONTROLLER 1:
    # UNIFORM FINE PRECISION
    # ========================================================

    if controller == "uniform":

        scale = FINE_SCALE
        mode = "FINE"


    # ========================================================
    # CONTROLLER 2:
    # GOAL-AWARE ADAPTIVE PRECISION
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
    # CONTROLLER 3:
    # PREDICTIVE RISK-AWARE PRECISION
    # ========================================================

    elif controller == "risk":

        # ----------------------------------------------------
        # Predict what would happen if we took the NEXT
        # coarse action.
        # ----------------------------------------------------

        predicted_delta = (
            delta_pos
            * COARSE_SCALE
        )

        # PsmEnv later converts action into movement using:
        #
        # action[:3] *= 0.01 * SCALING
        #
        # NeedleReach uses SCALING = 5.
        predicted_motion = (
            predicted_delta
            * 0.01
            * env.SCALING
        )

        predicted_position = (
            current
            + predicted_motion
        )

        # ----------------------------------------------------
        # Measure whether the predicted continuous movement
        # segment would approach critical anatomy.
        # ----------------------------------------------------

        predicted_clearance = (
            segment_point_distance(
                current,
                predicted_position,
                vessel
            )
        )

        # ----------------------------------------------------
        # Fine control is required if:
        #
        # 1. The NEXT coarse action would enter the risk
        #    region
        #
        # OR
        #
        # 2. We are already inside the risk region
        #
        # OR
        #
        # 3. We are near the final target
        # ----------------------------------------------------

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


    # --------------------------------------------------------
    # Apply selected precision / action scale
    # --------------------------------------------------------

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
    noise_seed
):

    # --------------------------------------------------------
    # SAME TASK GEOMETRY
    # --------------------------------------------------------

    # All three controllers receive the same task seed.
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
    # SAME RANDOM DISTURBANCE GENERATOR
    # --------------------------------------------------------

    rng = np.random.RandomState(
        noise_seed
    )


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    minimum_clearance = float(
        "inf"
    )

    fine_steps = 0
    coarse_steps = 0

    success = False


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
        # Precision-dependent uncertainty
        # ----------------------------------------------------

        if mode == "COARSE":

            noise_std = (
                COARSE_NOISE_STD
            )

            coarse_steps += 1

        else:

            noise_std = (
                FINE_NOISE_STD
            )

            fine_steps += 1


        # ----------------------------------------------------
        # Add execution uncertainty to XYZ action
        # ----------------------------------------------------

        action[:3] += rng.normal(
            loc=0.0,
            scale=noise_std,
            size=3
        )


        # ----------------------------------------------------
        # Keep actions within normal SurRoL range
        # ----------------------------------------------------

        action[:3] = np.clip(
            action[:3],
            -1.0,
            1.0
        )


        # ----------------------------------------------------
        # Execute action
        # ----------------------------------------------------

        obs, reward, done, info = (
            env.step(action)
        )

        current_position = (
            obs["achieved_goal"].copy()
        )


        # ----------------------------------------------------
        # CONTINUOUS CLEARANCE MEASUREMENT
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


    # --------------------------------------------------------
    # FINAL POSITION ERROR
    # --------------------------------------------------------

    final_error = np.linalg.norm(
        obs["desired_goal"]
        - obs["achieved_goal"]
    )


    # --------------------------------------------------------
    # SAFETY VIOLATION
    # --------------------------------------------------------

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
# EXPERIMENT
# ============================================================

controllers = [
    "uniform",
    "goal",
    "risk"
]


all_results = {
    name: []
    for name in controllers
}


print("\n================================================")
print(" PREDICTIVE RISK-AWARE DIAGNOSTIC")
print("================================================")

print(
    f"Trials:             "
    f"{NUM_TRIALS}"
)

print(
    f"Vessel offset:      "
    f"{VESSEL_OFFSET}"
)

print(
    f"Danger radius:      "
    f"{DANGER_RADIUS}"
)

print(
    f"Risk radius:        "
    f"{RISK_RADIUS}"
)

print(
    f"Fine noise std:     "
    f"{FINE_NOISE_STD}"
)

print(
    f"Coarse noise std:   "
    f"{COARSE_NOISE_STD}"
)

print(
    "================================================\n"
)


# ============================================================
# CREATE SURROL ENVIRONMENT
# ============================================================

env = NeedleReach(
    render_mode=None
)


# ============================================================
# RUN TRIALS
# ============================================================

for trial in range(NUM_TRIALS):

    task_seed = (
        BASE_SEED + trial
    )

    noise_seed = (
        5000 + trial
    )

    print(
        f"Trial {trial + 1:02d}",
        end=" | "
    )


    for controller in controllers:

        result = run_trial(
            env,
            controller,
            task_seed,
            noise_seed
        )

        all_results[
            controller
        ].append(result)


        print(
            f"{controller}: "
            f"S={int(result['success'])} "
            f"steps={result['steps']:02d} "
            f"clr={result['clearance']:.3f} "
            f"V={int(result['violation'])}",
            end=" | "
        )


    print()


# ============================================================
# CLEANUP
# ============================================================

env.close()

del env

gc.collect()


# ============================================================
# SUMMARY
# ============================================================

print("\n================================================")
print(" DIAGNOSTIC RESULTS")
print("================================================")


for controller in controllers:

    results = (
        all_results[controller]
    )


    success = np.mean([
        r["success"]
        for r in results
    ]) * 100


    steps = np.mean([
        r["steps"]
        for r in results
    ])


    clearance = np.mean([
        r["clearance"]
        for r in results
    ])


    violations = np.mean([
        r["violation"]
        for r in results
    ]) * 100


    error = np.mean([
        r["final_error"]
        for r in results
    ])


    fine = np.mean([
        r["fine_steps"]
        for r in results
    ])


    coarse = np.mean([
        r["coarse_steps"]
        for r in results
    ])


    print(
        f"\n{controller.upper()}"
    )

    print(
        f"Success rate:       "
        f"{success:.1f}%"
    )

    print(
        f"Average steps:      "
        f"{steps:.2f}"
    )

    print(
        f"Mean clearance:     "
        f"{clearance:.4f}"
    )

    print(
        f"Violation rate:     "
        f"{violations:.1f}%"
    )

    print(
        f"Final error:        "
        f"{error:.4f}"
    )

    print(
        f"Fine steps:         "
        f"{fine:.2f}"
    )

    print(
        f"Coarse steps:       "
        f"{coarse:.2f}"
    )


print("\n================================================")
print(" DIAGNOSTIC COMPLETE")
print("================================================\n")
