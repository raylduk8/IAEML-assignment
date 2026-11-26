"""Evaluate a trained PPO checkpoint.

Run from the repository root:

    PYTHONPATH=src python eval.py
"""

import argparse

import jax
import jax.numpy as jnp
from flax import serialization

from env.robotaxi import RobotaxiEnv
from algorithms.ppo import ActorCritic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="artifacts/robotaxi_ppo.msgpack",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    max_steps = 2500

    key = jax.random.PRNGKey(42)
    key, env_key, reset_key, model_key = jax.random.split(key, 4)

    env_params, init_state = RobotaxiEnv.init_params(
        key=env_key,
        map_id=1,
        max_steps=max_steps,
        discretization_scale=1,
        path_length=128,
        fps=60,
        perception_radius=5.0,
        num_ray_sensors=32,
    )

    model = ActorCritic(action_dim=2, hidden_dim=128)

    observation, state = RobotaxiEnv.reset(
        reset_key, env_params, init_state
    )
    model_params = model.init(model_key, observation.as_vector())

    with open(args.checkpoint, "rb") as checkpoint_file:
        model_params = serialization.from_bytes(
            model_params, checkpoint_file.read()
        )

    action_scale = jnp.array(
        [env_params.max_acceleration, env_params.max_steering_angle],
        dtype=jnp.float32,
    )

    print(f"Model loaded from {args.checkpoint}")

    successes = 0
    collisions = 0
    timeouts = 0
    episode_rewards = []
    episode_lengths = []

    for episode in range(args.episodes):
        key, reset_key = jax.random.split(key)
        observation, state = RobotaxiEnv.reset(
            reset_key, env_params, init_state
        )

        total_reward = 0.0
        last_reward = 0.0
        episode_length = 0

        for step in range(max_steps):
            mean, _, _ = model.apply(
                model_params, observation.as_vector()
            )
            action = jnp.tanh(mean) * action_scale

            key, step_key = jax.random.split(key)
            observation, state, reward, done, info = RobotaxiEnv.step(
                step_key, state, action, env_params
            )

            total_reward += float(reward)
            last_reward = float(reward)
            episode_length += 1

            if (
                episode == 0
                and args.verbose
                and (step % 100 == 0 or bool(done))
            ):
                print(
                    f"Step {step + 1:4d} | "
                    f"position {state.agent_pos.tolist()} | "
                    f"speed {float(state.speed):.2f} | "
                    f"goal distance {float(info['distance_to_goal']):.2f} | "
                    f"path distance {float(info['distance_to_path']):.2f} | "
                    f"action {action.tolist()} | "
                    f"reward {float(reward):+.2f}"
                )

            if bool(done):
                break

        distance = float(info["distance_to_goal"])

        if distance < 1.0:
            successes += 1
            result = "SUCCESS"
        elif last_reward <= -49.0:
            collisions += 1
            result = "COLLISION"
        else:
            timeouts += 1
            result = "TIMEOUT"

        episode_rewards.append(total_reward)
        episode_lengths.append(episode_length)

        print(
            f"Episode {episode + 1:2d}/{args.episodes} | "
            f"{result:9s} | "
            f"reward {total_reward:+8.2f} | "
            f"steps {episode_length:4d} | "
            f"goal distance {distance:.2f}"
        )

    print("\nEvaluation results:")
    print(f"Successes: {successes}/{args.episodes}")
    print(f"Collisions: {collisions}/{args.episodes}")
    print(f"Timeouts: {timeouts}/{args.episodes}")
    print(
        f"Average reward: "
        f"{sum(episode_rewards) / args.episodes:+.2f}"
    )
    print(
        f"Average episode length: "
        f"{sum(episode_lengths) / args.episodes:.1f}"
    )


if __name__ == "__main__":
    main()
