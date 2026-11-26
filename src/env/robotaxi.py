import jax
from jax import numpy as jnp
import equinox
import chex

import numpy as np

from functools import partial
from typing import Tuple, Dict, Any

from env.base import (
    BaseEnv,
    BaseEnvParams,
    BaseEnvState,
    BaseEnvObservation,
    FPS,
    FOV,
    NUM_RAY_SENSORS,
)
from env.tasks import BaseTaskSampler
from utils import utils


# Parameters specific to the robotaxi
class RobotaxiParams(BaseEnvParams):
    wheelbase: float
    max_speed: float
    max_acceleration: float
    max_steering_angle: float
    rolling_resistance: float
    # Distance between two consecutive waypoints of the reference route
    path_spacing: float
    # If True, the environment keeps a fixed, clearance-aware route
    # instead of recomputing the shortest path every second.
    use_reference_path: bool


def _build_reference_route(map_id: int, path_length: int):
    """Build a smooth, collision-aware reference route for the maps that are
    used in the RL experiments.

    The original shortest-path planner returns paths that touch obstacles at
    exactly the collision radius.  Such paths are fine for a point-mass agent,
    but a bicycle model cannot track them.  This route keeps a safe distance
    from all static obstacles and is smooth enough for the vehicle to follow.

    The route is returned in world coordinates and resampled to exactly
    ``path_length`` waypoints.
    """

    if map_id != 1:
        return None, None

    points = []

    def add_line(start, end):
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        length = np.linalg.norm(end - start)
        n = max(1, int(np.ceil(length / 0.05)))
        for i in range(n):
            points.append(start + (end - start) * i / n)

    def add_arc(center, angle_start, angle_end, radius=1.2):
        center = np.asarray(center, dtype=np.float64)
        n = max(1, int(np.ceil(abs(angle_end - angle_start) * radius / 0.05)))
        for i in range(n):
            angle = angle_start + (angle_end - angle_start) * i / n
            points.append(
                center + radius * np.array([np.cos(angle), np.sin(angle)])
            )

    # The path is designed around the static obstacles of map 1.  It climbs
    # the left corridor, crosses above the static block, descends between the
    # block and the inner wall, and finally approaches the goal from above.
    radius = 1.2

    add_line((2.0, 1.0), (2.0, 5.3))
    add_arc((2.0 + radius, 5.3), np.pi, np.pi / 2.0, radius)
    add_line((2.0 + radius, 5.3 + radius), (6.8, 5.3 + radius))
    add_arc((6.8, 5.3), np.pi / 2.0, 0.0, radius)
    add_line((6.8 + radius, 5.3), (6.8 + radius, 3.5))
    add_arc((6.8 + 2.0 * radius, 3.5), np.pi, 3.0 * np.pi / 2.0, radius)
    add_line((6.8 + 2.0 * radius, 3.5 - radius), (14.0, 3.5 - radius))
    add_arc((14.0, 3.5 - 2.0 * radius), np.pi / 2.0, 0.0, radius)
    add_line((14.0 + radius, 3.5 - 2.0 * radius), (14.0 + radius, 1.1))
    points.append(np.array([15.2, 1.1]))

    route = np.asarray(points, dtype=np.float64)
    # Remove consecutive duplicate points (junctions between lines/arcs).
    keep = np.ones(len(route), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-9
    route = route[keep]

    # Resample the route uniformly in arc length.
    segment_lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = cumulative[-1]
    samples = np.linspace(0.0, total_length, path_length)
    resampled = np.stack(
        [
            np.interp(samples, cumulative, route[:, 0]),
            np.interp(samples, cumulative, route[:, 1]),
        ],
        axis=1,
    )

    spacing = total_length / (path_length - 1)
    return resampled.astype(np.float32), spacing


# Additional information about the car
class RobotaxiState(BaseEnvState):
    speed: chex.Scalar


# Additional information available to the agent
class RobotaxiObservation(BaseEnvObservation):
    speed: chex.Scalar
    distance_to_goal: chex.Scalar
    direction_to_goal: chex.Array

    def as_vector(self):
        # Normalize the components to roughly [-1, 1].  This keeps the input
        # scale stable across different maps and makes the value function
        # easier to fit.
        return jnp.concatenate([
            jnp.atleast_1d(self.distance_to_path) / 5.0,
            self.direction_of_path.reshape(-1),
            self.collision_rays.reshape(-1) / 5.0,
            jnp.atleast_1d(self.speed) / 2.0,
            jnp.atleast_1d(self.distance_to_goal) / 20.0,
            self.direction_to_goal.reshape(-1),
        ])


class RobotaxiEnv(BaseEnv):

    def init_params(
        key: chex.PRNGKey,
        map_id: int,
        max_steps: int,
        path_length: int,
        discretization_scale: int = 1,
        perception_radius: float = 5,
        num_ray_sensors: int = NUM_RAY_SENSORS,
        fov: float = FOV,
        fps: int = FPS,
    ) -> Tuple[RobotaxiParams, RobotaxiState]:

        # Reuse the map and initial positions from BaseEnv
        base_params, base_state = BaseEnv.init_params(
            key=key,
            map_id=map_id,
            max_steps=max_steps,
            path_length=path_length,
            discretization_scale=discretization_scale,
            perception_radius=perception_radius,
            num_ray_sensors=num_ray_sensors,
            fov=fov,
            fps=fps,
        )

        route, route_spacing = _build_reference_route(map_id, path_length)

        # The original maps were designed for a point-mass agent.  With the
        # bicycle model a speed of 4.0 and a wheelbase of 2.0 give a minimum
        # turning radius of almost 3 cells, which is wider than most free
        # corridors of map 1.  The vehicle is therefore tuned to be slower and
        # more manoeuvrable.
        params = RobotaxiParams(
            max_steps_in_episode=base_params.max_steps_in_episode,
            fps=base_params.fps,
            step_size=base_params.step_size,
            map_height_width=base_params.map_height_width,
            nav_grid_shape_dtype=base_params.nav_grid_shape_dtype,
            path_array_shape_dtype=base_params.path_array_shape_dtype,
            discretization_scale=base_params.discretization_scale,
            num_ray_sensors=base_params.num_ray_sensors,
            agent_FOV=base_params.agent_FOV,
            perception_radius=base_params.perception_radius,

            wheelbase=1.5,
            max_speed=2.0,
            max_acceleration=2.0,
            max_steering_angle=1.1,
            rolling_resistance=0.1,
            path_spacing=0.0 if route_spacing is None else float(route_spacing),
            use_reference_path=route is not None,
        )

        state = RobotaxiState(
            time=base_state.time,
            goal_pos=base_state.goal_pos,
            agent_pos=base_state.agent_pos,
            agent_forward_dir=base_state.agent_forward_dir,
            static_obstacles=base_state.static_obstacles,
            kinematic_obstacles=base_state.kinematic_obstacles,
            kinematic_obst_velocities=base_state.kinematic_obst_velocities,
            path_array=base_state.path_array,
            speed=jnp.asarray(0.0, dtype=jnp.float32),
        )

        if route is not None:
            state = equinox.tree_at(
                lambda s: s.path_array,
                state,
                jnp.asarray(route, dtype=jnp.float32),
            )

        return params, state

    @partial(jax.jit, static_argnames=("env_params",))
    def reset(
        key: chex.PRNGKey,
        env_params: RobotaxiParams,
        init_state: RobotaxiState | None,
    ):
        if init_state is None:
            raise Exception("init_state is None is Not implemented!")

        state = init_state
        obs = RobotaxiEnv.get_observation(state, env_params)

        return obs, state

    @partial(jax.jit, static_argnames=("env_params",))
    def step(
        key: chex.PRNGKey,
        env_state: RobotaxiState,
        action: chex.Array,
        env_params: RobotaxiParams,
    ):
        # Action: [acceleration, steering_angle]
        acceleration = jnp.clip(
            action[0],
            -env_params.max_acceleration,
            env_params.max_acceleration,
        )

        steering_angle = jnp.clip(
            action[1],
            -env_params.max_steering_angle,
            env_params.max_steering_angle,
        )

        dt = env_params.step_size

        # 1. Update the car speed
        new_speed = env_state.speed + (
            acceleration - env_params.rolling_resistance * env_state.speed
        ) * dt

        new_speed = jnp.clip(new_speed, 0.0, env_params.max_speed)

        # 2. Calculate the current heading angle
        heading = jnp.arctan2(
            env_state.agent_forward_dir[1],
            env_state.agent_forward_dir[0],
        )

        # 3. Update the heading using the bicycle model
        new_heading = heading + (
            new_speed / env_params.wheelbase
        ) * jnp.tan(steering_angle) * dt

        new_forward_dir = jnp.array([
            jnp.cos(new_heading),
            jnp.sin(new_heading),
        ])

        # 4. Update the car position
        movement = new_speed * new_forward_dir * dt
        new_agent_pos = env_state.agent_pos + movement

        # 5. Move dynamic obstacles
        new_kinematic_obstacles = BaseEnv._move_kinematic_obstacles(
            env_state, env_params
        )

        # 6. Update time
        new_time = env_state.time + 1

        # 7. Update the path once per second.  When a fixed reference route is
        # used, the path is kept unchanged: it already has safe clearance and
        # recomputing the shortest path would destroy it.
        obstacles = jnp.concatenate(
            [env_state.static_obstacles, new_kinematic_obstacles],
            axis=0,
        )

        if env_params.use_reference_path:
            new_path = env_state.path_array
        else:
            update_path = jnp.mod(new_time, env_params.fps) == 0
            new_path = jax.lax.cond(
                update_path,
                lambda _: BaseEnv._find_path(
                    new_agent_pos,
                    env_state.goal_pos,
                    obstacles,
                    env_params,
                ),
                lambda _: env_state.path_array,
                None,
            )

        # 8. Create the new state
        new_state = RobotaxiState(
            time=new_time,
            goal_pos=env_state.goal_pos,
            agent_pos=new_agent_pos,
            agent_forward_dir=new_forward_dir,
            static_obstacles=env_state.static_obstacles,
            kinematic_obstacles=new_kinematic_obstacles,
            kinematic_obst_velocities=env_state.kinematic_obst_velocities,
            path_array=new_path,
            speed=new_speed,
        )

        # 9. Check termination conditions
        goal_done = BaseEnv._check_goal(
            new_agent_pos, env_state.goal_pos
        )

        collision_done = BaseEnv._check_collisions(
            new_agent_pos, obstacles
        )

        time_done = new_time >= env_params.max_steps_in_episode

        done = jnp.logical_or(
            goal_done,
            jnp.logical_or(collision_done, time_done),
        )

        # 10. Generate observation
        obs = RobotaxiEnv.get_observation(new_state, env_params)

        # 11. Calculate reward
        old_distance = jnp.linalg.norm(
            env_state.goal_pos - env_state.agent_pos
        )

        new_distance = jnp.linalg.norm(
            env_state.goal_pos - new_agent_pos
        )

        progress_reward = old_distance - new_distance

        # Progress along the reference route.  This is the main dense signal:
        # reaching the goal requires first moving *away* from it (the route
        # goes around the static block), so pure goal-distance shaping would
        # punish the correct behaviour.
        old_path_idx = jnp.argmin(
            jnp.linalg.norm(env_state.path_array - env_state.agent_pos, axis=1)
        )
        new_path_idx = jnp.argmin(
            jnp.linalg.norm(env_state.path_array - new_agent_pos, axis=1)
        )
        route_progress = (
            (new_path_idx - old_path_idx).astype(jnp.float32)
            * env_params.path_spacing
        )

        # Reward for pointing along the route and for staying close to it.
        path_alignment = jnp.dot(
            new_forward_dir, obs.direction_of_path
        )

        shaped_reward = (
            0.5 * progress_reward
            + 2.0 * route_progress
            - 0.10 * obs.distance_to_path
            + 0.02 * path_alignment
            - 0.01
        )

        reward = jnp.where(
            goal_done,
            100.0,
            jnp.where(
                collision_done,
                -50.0,
                jnp.where(
                    time_done,
                    shaped_reward - 10.0,
                    shaped_reward,
                ),
            ),
        )

        info = {
            "time": new_time,
            "speed": new_speed,
            "distance_to_goal": obs.distance_to_goal,
            "distance_to_path": obs.distance_to_path,
            "direction_of_path": obs.direction_of_path,
        }

        return obs, new_state, reward, done, info

    def get_observation(
        env_state: RobotaxiState,
        env_params: RobotaxiParams,
    ) -> RobotaxiObservation:

        # Get the original observations from BaseEnv
        base_obs = BaseEnv.get_observation(env_state, env_params)

        # Calculate distance and direction to the goal
        goal_vector = env_state.goal_pos - env_state.agent_pos

        distance_to_goal = jnp.linalg.norm(goal_vector)

        direction_to_goal = goal_vector / (distance_to_goal + 1e-8)

        return RobotaxiObservation(
            distance_to_path=base_obs.distance_to_path,
            direction_of_path=base_obs.direction_of_path,
            collision_rays=base_obs.collision_rays,
            speed=env_state.speed,
            distance_to_goal=distance_to_goal,
            direction_to_goal=direction_to_goal,
        )