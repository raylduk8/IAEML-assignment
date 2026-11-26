import jax
import jax.numpy as jnp

from env.robotaxi import RobotaxiEnv
from algorithms.ppo import (
    ActorCritic,
    collect_rollout,
    compute_gae,
    ppo_loss
)
from utils.autoreset import AutoResetWrapper


# Initialize environment
key = jax.random.PRNGKey(0)

env_params, init_state = RobotaxiEnv.init_params(
    key=key,
    map_id=1,
    max_steps=1000,
    discretization_scale=1,
    path_length=100,
    fps=60,
    perception_radius=5.0,
    num_ray_sensors=32,
)

env = AutoResetWrapper(RobotaxiEnv, env_params, init_state)

action_scale = jnp.array([
    env_params.max_acceleration,
    env_params.max_steering_angle,
])

# Reset environment
key, reset_key = jax.random.split(key)
observation, env_state = env.reset(reset_key)

# Initialize model
model = ActorCritic()

key, model_key = jax.random.split(key)
model_params = model.init(model_key, observation.as_vector())

# Collect rollout
rollout, final_state, final_obs, key = collect_rollout(
    model,
    model_params,
    env,
    env_state,
    observation,
    key,
    num_steps=128,
    action_scale=action_scale,
)

# Unpack rollout
observations, actions, raw_actions, log_probs, values, rewards, dones = rollout

# Calculate GAE
last_value = model.apply(
    model_params,
    final_obs.as_vector()
)[2]

advantages, returns = compute_gae(
    rewards,
    values,
    dones,
    last_value
)

# Normalize advantages
advantages = (
    advantages - advantages.mean()
) / (advantages.std() + 1e-8)

# Create training batch
batch = (
    observations,
    raw_actions,
    log_probs,
    advantages,
    returns
)

# Calculate PPO loss
loss, metrics = ppo_loss(
    model,
    model_params,
    batch,
    action_scale,
)

print("Total loss:", loss)
print("Policy loss:", metrics["policy_loss"])
print("Value loss:", metrics["value_loss"])
print("Entropy:", metrics["entropy"])