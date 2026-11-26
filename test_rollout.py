import jax
import jax.numpy as jnp

from env.robotaxi import RobotaxiEnv
from algorithms.ppo import ActorCritic, collect_rollout, compute_gae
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

# Initialize neural network
model = ActorCritic()

key, model_key = jax.random.split(key)
model_params = model.init(model_key, observation.as_vector())

# Collect experience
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

# Unpack collected data
observations, actions, raw_actions, log_probs, values, rewards, dones = rollout

# Calculate value of the final observation
last_value = model.apply(
    model_params,
    final_obs.as_vector()
)[2]

# Calculate advantages and returns
advantages, returns = compute_gae(
    rewards,
    values,
    dones,
    last_value
)

print("Advantages:", advantages.shape)
print("Returns:", returns.shape)

print("Mean advantage:", advantages.mean())
print("Mean return:", returns.mean())

# Print rollout information
print("Observations:", observations.shape)
print("Actions:", actions.shape)
print("Raw actions:", raw_actions.shape)
print("Log probabilities:", log_probs.shape)
print("Values:", values.shape)
print("Rewards:", rewards.shape)
print("Dones:", dones.shape)

print("Total reward:", rewards.sum())
print("Completed episodes:", dones.sum())