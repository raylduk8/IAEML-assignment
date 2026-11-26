"""Rule-based expert used to warm-start PPO.

The expert follows the reference route with a Stanley controller and brakes
when a moving obstacle is close in front.  It is used only to collect
demonstrations for behaviour cloning; the delivered agent is the PPO policy.
"""

import numpy as np
import jax.numpy as jnp


def expert_action(
    state,
    env_params,
    path,
    k=1.5,
    v_turn=0.6,
    v_cruise=1.2,
    obstacle_brake_distance=2.4,
):
    """Compute an expert action for the current environment state.

    Parameters
    ----------
    state : RobotaxiState
    env_params : RobotaxiParams
    path : np.ndarray, shape (N, 2)
        Reference route in world coordinates.
    """
    position = np.asarray(state.agent_pos, dtype=np.float64)
    forward = np.asarray(state.agent_forward_dir, dtype=np.float64)
    path = np.asarray(path, dtype=np.float64)

    distances = np.linalg.norm(path - position, axis=1)
    closest = int(np.argmin(distances))

    # Local tangent of the route.
    next_idx = min(closest + 2, len(path) - 1)
    prev_idx = max(closest - 1, 0)
    tangent = path[next_idx] - path[prev_idx]
    tangent /= np.linalg.norm(tangent) + 1e-9

    # Heading error (positive means the route turns left).
    heading_error = np.arctan2(
        forward[0] * tangent[1] - forward[1] * tangent[0],
        forward[0] * tangent[0] + forward[1] * tangent[1],
    )

    # Cross-track error (positive means the car is left of the route).
    relative = position - path[closest]
    cross_track = (
        tangent[0] * relative[1] - tangent[1] * relative[0]
    )

    speed = max(float(state.speed), 0.3)
    steering = heading_error - np.arctan(k * cross_track / speed)
    steering = np.clip(
        steering,
        -env_params.max_steering_angle,
        env_params.max_steering_angle,
    )

    target_speed = v_turn if abs(heading_error) > 0.25 else v_cruise

    # Stop for moving obstacles that are close and in front of the car.
    kinematic = np.asarray(state.kinematic_obstacles, dtype=np.float64)
    if len(kinematic) > 0:
        relative_obstacles = kinematic - position
        obstacle_distances = np.linalg.norm(relative_obstacles, axis=1)
        ahead = relative_obstacles @ forward > -0.2
        danger = (obstacle_distances < obstacle_brake_distance) & ahead
        if np.any(danger):
            target_speed = 0.0

    acceleration = np.clip(
        2.5 * (target_speed - float(state.speed)),
        -env_params.max_acceleration,
        env_params.max_acceleration,
    )

    return jnp.asarray(
        [acceleration, steering], dtype=jnp.float32
    )
