import jax
import jax.numpy as jnp

from algorithms.ppo import ActorCritic, get_action


model = ActorCritic()

observation = jnp.zeros((71,), dtype=jnp.float32)

key = jax.random.PRNGKey(0)

params = model.init(key, observation)

key, action_key = jax.random.split(key)

action_scale = jnp.array([2.0, 1.1])

action, log_prob, value, raw_action = get_action(
    model,
    params,
    observation,
    action_key,
    action_scale,
)

print("Action:", action)
print("Log probability:", log_prob)
print("Value:", value)
print("Raw action:", raw_action)