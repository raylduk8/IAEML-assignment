"""Warm-start the PPO policy with behaviour cloning from the expert.

The reference route and the tuned bicycle model make the task feasible, but
the first turn is narrow enough that a randomly initialised Gaussian policy
rarely survives long enough to receive the goal reward.  We therefore collect
a small demonstration dataset with the rule-based expert and fit the policy
mean with supervised learning.  PPO is then fine-tuned in the real
environment (see train.py --init-checkpoint).

Run from the repository root:

    PYTHONPATH=src python pretrain_bc.py
"""

import argparse
import os

import equinox
import flax.core
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from algorithms.expert import expert_action
from algorithms.ppo import ActorCritic
from env.robotaxi import RobotaxiEnv


def is_safe(state, env_params, margin=1.05):
    position = np.asarray(state.agent_pos)
    obstacles = np.concatenate(
        [
            np.asarray(state.static_obstacles),
            np.asarray(state.kinematic_obstacles),
        ],
        axis=0,
    )
    obstacle_distance = np.linalg.norm(
        obstacles - position[None, :], axis=1
    ).min()
    goal_distance = np.linalg.norm(
        np.asarray(state.goal_pos) - position
    )
    return obstacle_distance > margin and goal_distance > margin


def perturb_state(key, state, env_params, route):
    """Create a randomised but safe initial state.

    Half of the episodes start near the beginning of the route (with a small
    position/heading perturbation); the other half start at a random route
    waypoint.  This gives the policy demonstrations from states it will visit
    as well as states it may drift into.
    """
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))

    position = np.asarray(state.agent_pos, dtype=np.float64).copy()
    forward = np.asarray(state.agent_forward_dir, dtype=np.float64).copy()
    speed = float(state.speed)

    if rng.random() < 0.5:
        # Near the map start.
        position[0] += rng.uniform(-0.10, 0.10)
        position[1] += rng.uniform(-0.05, 0.15)
        angle = np.arctan2(forward[1], forward[0]) + rng.uniform(-0.08, 0.08)
        speed = rng.uniform(0.0, 0.3)
    else:
        # Random point along the reference route.
        index = int(rng.integers(8, max(9, len(route) - 25)))
        position = np.asarray(route[index], dtype=np.float64).copy()
        tangent = np.asarray(route[index + 2]) - np.asarray(route[index - 2])
        angle = np.arctan2(tangent[1], tangent[0]) + rng.uniform(-0.08, 0.08)
        speed = rng.uniform(0.2, 1.2)

    forward = np.array([np.cos(angle), np.sin(angle)])

    # Randomise the phase of the moving obstacles.
    kinematic = np.asarray(state.kinematic_obstacles, dtype=np.float64)
    velocities = np.asarray(
        state.kinematic_obst_velocities, dtype=np.float64
    )
    if len(kinematic) > 0:
        offset = rng.uniform(-3.0, 3.0)
        map_width, map_height = env_params.map_height_width[1], env_params.map_height_width[0]
        kinematic = kinematic + offset * velocities
        kinematic = np.stack(
            [
                np.mod(kinematic[:, 0], map_width),
                np.mod(kinematic[:, 1], map_height),
            ],
            axis=1,
        )

    new_state = state
    new_state = equinox.tree_at(
        lambda s: s.agent_pos,
        new_state,
        jnp.asarray(position, dtype=jnp.float32),
    )
    new_state = equinox.tree_at(
        lambda s: s.agent_forward_dir,
        new_state,
        jnp.asarray(forward, dtype=jnp.float32),
    )
    new_state = equinox.tree_at(
        lambda s: s.speed,
        new_state,
        jnp.asarray(speed, dtype=jnp.float32),
    )
    new_state = equinox.tree_at(
        lambda s: s.kinematic_obstacles,
        new_state,
        jnp.asarray(kinematic, dtype=jnp.float32),
    )

    return new_state


def collect_demonstrations(
    env_params,
    init_state,
    route,
    action_scale,
    num_episodes,
    max_steps,
    seed=0,
):
    observations = []
    targets = []

    key = jax.random.PRNGKey(seed)
    step_key = jax.random.PRNGKey(seed + 1)
    rng = np.random.default_rng(seed)

    scale = np.asarray(action_scale)

    for episode in range(num_episodes):
        key, reset_key, perturb_key = jax.random.split(key, 3)
        observation, state = RobotaxiEnv.reset(
            reset_key, env_params, init_state
        )

        for _ in range(10):
            candidate = perturb_state(
                perturb_key, init_state, env_params, route
            )
            if is_safe(candidate, env_params):
                state = candidate
                break
        observation = RobotaxiEnv.get_observation(state, env_params)

        episode_length = 0

        for step in range(max_steps):
            observation_vector = np.asarray(
                observation.as_vector(), dtype=np.float32
            )
            action = expert_action(state, env_params, route)
            action_np = np.asarray(action, dtype=np.float64)

            # Saturating inverse of the tanh squashing used by the policy.
            normalised = np.clip(
                action_np / scale, -0.999, 0.999
            )
            raw_target = np.arctanh(normalised)

            observations.append(observation_vector)
            targets.append(raw_target.astype(np.float32))

            # Add exploration noise to the executed action so that the
            # dataset contains recovery states as well.
            if rng.random() < 0.30:
                noise = rng.normal(0.0, 1.0, size=2)
                noisy = action_np + noise * np.array([0.35, 0.20])
            else:
                noisy = action_np.copy()
            noisy = np.clip(noisy, -scale, scale)

            step_key, step_key_2 = jax.random.split(step_key)
            observation, state, reward, done, info = RobotaxiEnv.step(
                step_key_2,
                state,
                jnp.asarray(noisy, dtype=jnp.float32),
                env_params,
            )
            episode_length += 1

            if bool(done):
                break

        print(
            f"Demonstration {episode + 1:2d}/{num_episodes} | "
            f"steps {episode_length:4d} | "
            f"final goal distance {float(info['distance_to_goal']):.2f} | "
            f"reward {float(reward):+.1f}"
        )

    observations = np.stack(observations)
    targets = np.stack(targets)
    print(
        f"Collected {len(observations)} transitions "
        f"({observations.nbytes / 1e6:.1f} MB)"
    )
    return observations, targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--out", default="artifacts/robotaxi_bc.msgpack"
    )
    args = parser.parse_args()

    os.makedirs("artifacts", exist_ok=True)

    key = jax.random.PRNGKey(0)
    key, env_key, reset_key, model_key = jax.random.split(key, 4)

    env_params, init_state = RobotaxiEnv.init_params(
        key=env_key,
        map_id=1,
        max_steps=2500,
        discretization_scale=1,
        path_length=128,
        fps=60,
        perception_radius=5.0,
        num_ray_sensors=32,
    )

    action_scale = jnp.array(
        [env_params.max_acceleration, env_params.max_steering_angle],
        dtype=jnp.float32,
    )

    route = np.asarray(init_state.path_array, dtype=np.float64)

    observations, targets = collect_demonstrations(
        env_params,
        init_state,
        route,
        action_scale,
        args.episodes,
        max_steps=2500,
        seed=0,
    )

    model = ActorCritic(action_dim=2, hidden_dim=128)
    model_params = model.init(
        model_key,
        jnp.zeros((71,), dtype=jnp.float32),
    )

    def bc_loss(params, batch_observations, batch_targets):
        mean, _, _ = model.apply(params, batch_observations)
        return jnp.mean((mean - batch_targets) ** 2)

    loss_and_grad = jax.jit(
        jax.value_and_grad(bc_loss)
    )
    optimizer = optax.adam(args.learning_rate)
    opt_state = optimizer.init(model_params)

    rng = np.random.default_rng(0)
    num_samples = len(observations)

    for step in range(args.train_steps):
        indices = rng.integers(0, num_samples, size=args.batch_size)
        batch_observations = jnp.asarray(observations[indices])
        batch_targets = jnp.asarray(targets[indices])

        loss, grads = loss_and_grad(
            model_params, batch_observations, batch_targets
        )
        updates, opt_state = optimizer.update(
            grads, opt_state, model_params
        )
        model_params = optax.apply_updates(model_params, updates)

        if step % 500 == 0 or step == args.train_steps - 1:
            print(
                f"BC step {step:4d} | MSE {float(loss):.6f}",
                flush=True,
            )

    # A smaller initial exploration scale makes PPO fine-tuning start close to
    # the expert instead of immediately overwriting it.
    unfrozen = flax.core.unfreeze(model_params)
    unfrozen["params"]["log_std"] = jnp.full((2,), -1.0)
    model_params = flax.core.freeze(unfrozen)

    with open(args.out, "wb") as checkpoint_file:
        checkpoint_file.write(serialization.to_bytes(model_params))

    print(f"Behaviour-cloning checkpoint saved to {args.out}")

    # Quick deterministic rollout of the cloned policy.
    observation, state = RobotaxiEnv.reset(
        reset_key, env_params, init_state
    )
    total_reward = 0.0
    for step in range(2500):
        mean, _, _ = model.apply(
            model_params, observation.as_vector()
        )
        action = jnp.tanh(mean) * action_scale
        key, step_key = jax.random.split(key)
        observation, state, reward, done, info = RobotaxiEnv.step(
            step_key, state, action, env_params
        )
        total_reward += float(reward)
        if bool(done):
            break

    print(
        f"BC policy rollout: steps {step + 1} | "
        f"goal distance {float(info['distance_to_goal']):.2f} | "
        f"return {total_reward:+.1f}"
    )


if __name__ == "__main__":
    main()
