"""Train a PPO agent for the robotaxi environment.

Run from the repository root:

    PYTHONPATH=src python train.py
"""

import argparse
import csv
import os
import time

import flax.core
import jax
import jax.numpy as jnp
import optax
from flax import serialization

from env.robotaxi import RobotaxiEnv
from algorithms.ppo import (
    ActorCritic,
    collect_rollout,
    compute_gae,
    update_model,
)
from utils.autoreset import AutoResetWrapper


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 0

# PPO
NUM_UPDATES = 600
NUM_STEPS = 256
NUM_EPOCHS = 4
NUM_MINIBATCHES = 4
LEARNING_RATE = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPSILON = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01

# Environment
MAP_ID = 1
MAX_STEPS = 2500
PATH_LENGTH = 128
PERCEPTION_RADIUS = 5.0
NUM_RAY_SENSORS = 32

# Evaluation / checkpointing
EVAL_EVERY = 20
EVAL_KEY = jax.random.PRNGKey(12345)


def evaluate_policy(model, model_params, env_params, init_state, action_scale):
    """Run one deterministic episode and return (success, collision, steps,
    episode_return, final distance to goal)."""
    key = jax.random.PRNGKey(SEED + 1000)
    observation, state = RobotaxiEnv.reset(key, env_params, init_state)

    total_reward = 0.0
    success = False
    collision = False
    steps = 0

    for step in range(MAX_STEPS):
        mean, _, _ = model.apply(model_params, observation.as_vector())
        action = jnp.tanh(mean) * action_scale

        key, step_key = jax.random.split(key)
        observation, state, reward, done, info = RobotaxiEnv.step(
            step_key, state, action, env_params
        )

        total_reward += float(reward)
        steps = step + 1

        if bool(done):
            distance = float(info["distance_to_goal"])
            success = distance < 1.0
            # The goal reward is 100, a collision is -50.
            collision = (not success) and float(reward) <= -49.0
            break

    distance = float(info["distance_to_goal"])
    return success, collision, steps, total_reward, distance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=NUM_UPDATES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Optional behaviour-cloning checkpoint used to initialise the policy.",
    )
    parser.add_argument(
        "--checkpoint",
        default="artifacts/robotaxi_ppo.msgpack",
        help="Where to save the best PPO checkpoint.",
    )
    parser.add_argument(
        "--log",
        default="reports/training_log.csv",
    )
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--clip-epsilon", type=float, default=CLIP_EPSILON)
    parser.add_argument("--entropy-coef", type=float, default=ENTROPY_COEF)
    parser.add_argument(
        "--log-std",
        type=float,
        default=None,
        help="Optional initial log standard deviation of the Gaussian policy.",
    )
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    args = parser.parse_args()

    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    key = jax.random.PRNGKey(args.seed)
    key, env_key, reset_key, model_key = jax.random.split(key, 4)

    env_params, init_state = RobotaxiEnv.init_params(
        key=env_key,
        map_id=MAP_ID,
        max_steps=MAX_STEPS,
        discretization_scale=1,
        path_length=PATH_LENGTH,
        fps=60,
        perception_radius=PERCEPTION_RADIUS,
        num_ray_sensors=NUM_RAY_SENSORS,
    )

    action_scale = jnp.array(
        [env_params.max_acceleration, env_params.max_steering_angle],
        dtype=jnp.float32,
    )

    env = AutoResetWrapper(RobotaxiEnv, env_params, init_state)
    observation, env_state = env.reset(reset_key)

    model = ActorCritic(action_dim=2, hidden_dim=128)
    model_params = model.init(model_key, observation.as_vector())

    if args.init_checkpoint is not None:
        with open(args.init_checkpoint, "rb") as checkpoint_file:
            model_params = serialization.from_bytes(
                model_params, checkpoint_file.read()
            )
        print(f"Initialised policy from {args.init_checkpoint}")

    if args.log_std is not None:
        unfrozen = flax.core.unfreeze(model_params)
        unfrozen["params"]["log_std"] = jnp.full(
            (2,), args.log_std, dtype=jnp.float32
        )
        model_params = flax.core.freeze(unfrozen)
        print(f"Initial log_std set to {args.log_std}")

    optimizer = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(args.learning_rate),
    )
    opt_state = optimizer.init(model_params)

    batch_size = NUM_STEPS // NUM_MINIBATCHES

    log_path = args.log

    # Evaluate (and keep) the initial policy before PPO touches it.
    (
        init_success,
        init_collision,
        init_steps,
        init_return,
        init_distance,
    ) = evaluate_policy(
        model, model_params, env_params, init_state, action_scale
    )
    print(
        f"Initial policy | success {init_success} | "
        f"steps {init_steps} | return {init_return:+.1f} | "
        f"goal distance {init_distance:.2f}"
    )

    best_success_steps = float("inf")
    if init_success:
        best_success_steps = init_steps
        with open(args.checkpoint, "wb") as checkpoint_file:
            checkpoint_file.write(serialization.to_bytes(model_params))

    with open(log_path, "w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(
            [
                "update",
                "mean_reward",
                "episodes",
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "eval_success",
                "eval_collision",
                "eval_steps",
                "eval_return",
                "eval_distance",
            ]
        )

        start_time = time.time()

        for update in range(args.updates):
            rollout, env_state, observation, key = collect_rollout(
                model,
                model_params,
                env,
                env_state,
                observation,
                key,
                NUM_STEPS,
                action_scale,
            )

            (
                observations,
                actions,
                raw_actions,
                old_log_probs,
                values,
                rewards,
                dones,
            ) = rollout

            last_value = model.apply(
                model_params, observation.as_vector()
            )[2]

            advantages, returns = compute_gae(
                rewards,
                values,
                dones,
                last_value,
                GAMMA,
                GAE_LAMBDA,
            )

            advantages = (
                advantages - jnp.mean(advantages)
            ) / (jnp.std(advantages) + 1e-8)

            batch = (
                observations,
                raw_actions,
                old_log_probs,
                advantages,
                returns,
            )

            for epoch in range(args.epochs):
                key, shuffle_key = jax.random.split(key)
                indices = jax.random.permutation(shuffle_key, NUM_STEPS)

                for start in range(0, NUM_STEPS, batch_size):
                    minibatch_indices = indices[start : start + batch_size]
                    minibatch = tuple(
                        data[minibatch_indices] for data in batch
                    )
                    model_params, opt_state, loss, metrics = update_model(
                        model,
                        model_params,
                        optimizer,
                        opt_state,
                        minibatch,
                        action_scale,
                        clip_epsilon=args.clip_epsilon,
                        entropy_coef=args.entropy_coef,
                    )

            mean_reward = float(jnp.mean(rewards))
            episodes = int(jnp.sum(dones))

            eval_success = ""
            eval_collision = ""
            eval_steps = ""
            eval_return = ""
            eval_distance = ""

            if (update + 1) % args.eval_every == 0 or update == args.updates - 1:
                (
                    eval_success,
                    eval_collision,
                    eval_steps,
                    epoch_return,
                    eval_distance,
                ) = evaluate_policy(
                    model,
                    model_params,
                    env_params,
                    init_state,
                    action_scale,
                )
                eval_return = epoch_return

                # Keep the fastest successful policy seen during training.
                if eval_success and eval_steps < best_success_steps:
                    best_success_steps = eval_steps
                    with open(args.checkpoint, "wb") as checkpoint_file:
                        checkpoint_file.write(
                            serialization.to_bytes(model_params)
                        )

            writer.writerow(
                [
                    update + 1,
                    mean_reward,
                    episodes,
                    float(loss),
                    float(metrics["policy_loss"]),
                    float(metrics["value_loss"]),
                    float(metrics["entropy"]),
                    eval_success,
                    eval_collision,
                    eval_steps,
                    eval_return,
                    eval_distance,
                ]
            )
            log_file.flush()

            if (update + 1) % args.eval_every == 0 or update == 0:
                elapsed = time.time() - start_time
                print(
                    f"Update {update + 1:4d}/{args.updates} | "
                    f"reward {mean_reward:+.3f} | "
                    f"episodes {episodes:3d} | "
                    f"loss {float(loss):+.3f} | "
                    f"eval success {eval_success} | "
                    f"eval return {eval_return if eval_return != '' else 0.0:+.1f} | "
                    f"time {elapsed:5.0f}s",
                    flush=True,
                )

    # Always keep a final checkpoint as well.
    final_path = args.checkpoint.replace(".msgpack", "_final.msgpack")
    with open(final_path, "wb") as checkpoint_file:
        checkpoint_file.write(serialization.to_bytes(model_params))

    print(f"Training finished. Checkpoints: {args.checkpoint}, {final_path}")


if __name__ == "__main__":
    main()
