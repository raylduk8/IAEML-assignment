import jax.numpy as jnp
import jax
import optax
import flax.linen as nn


class ActorCritic(nn.Module):
    action_dim: int = 2
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, observation):

        # Shared neural network layers
        x = nn.Dense(self.hidden_dim)(observation)
        x = nn.relu(x)

        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)

        # Actor: predicts action distribution parameters
        mean = nn.Dense(self.action_dim)(x)

        log_std = self.param(
            "log_std",
            nn.initializers.zeros,
            (self.action_dim,)
        )

        log_std = jnp.broadcast_to(log_std, mean.shape)

        # Critic: predicts state value
        value = nn.Dense(1)(x)
        value = jnp.squeeze(value, axis=-1)

        return mean, log_std, value

def get_action(model, params, observation, key, action_scale):
    # Get Actor and Critic outputs
    mean, log_std, value = model.apply(params, observation)

    # Calculate standard deviation
    std = jnp.exp(log_std)

    # Sample an action from Gaussian distribution
    noise = jax.random.normal(key, shape=mean.shape)
    raw_action = mean + std * noise

    # Limit actions using tanh
    normalized_action = jnp.tanh(raw_action)

    # Scale actions to environment limits
    action = normalized_action * action_scale

    # Calculate Gaussian log probability
    log_prob = -0.5 * (
        ((raw_action - mean) / std) ** 2
        + 2 * log_std
        + jnp.log(2 * jnp.pi)
    )

    log_prob = jnp.sum(log_prob)

    # Correct log probability after tanh transformation
    log_prob -= jnp.sum(
        jnp.log(1.0 - normalized_action ** 2 + 1e-6)
    )

    # Correct for action scaling
    log_prob -= jnp.sum(jnp.log(action_scale))

    return action, log_prob, value, raw_action

def collect_rollout(model, model_params, env, env_state,
                    observation, key, num_steps, action_scale):

    def step_fn(carry, unused):
        state, obs, rng = carry

        # Split random keys
        rng, action_key, env_key = jax.random.split(rng, 3)

        # Convert observation to a vector
        obs_vector = obs.as_vector()

        # Select an action
        action, log_prob, value, raw_action = get_action(
            model, model_params, obs_vector, action_key, action_scale
        )

        # Perform the action in the environment
        next_obs, next_state, reward, done, info = env.step(
            env_key, state, action
        )

        # Save experience
        transition = (
            obs_vector,
            action,
            raw_action,
            log_prob,
            value,
            reward,
            done
        )

        return (next_state, next_obs, rng), transition

    # Collect multiple steps
    (final_state, final_obs, key), rollout = jax.lax.scan(
        step_fn,
        (env_state, observation, key),
        None,
        length=num_steps
    )

    return rollout, final_state, final_obs, key

def compute_gae(rewards, values, dones, last_value,
                gamma=0.99, gae_lambda=0.95):

    # Get value predictions for the next states
    next_values = jnp.concatenate([
        values[1:],
        jnp.array([last_value])
    ])

    # Calculate TD errors
    deltas = (
        rewards
        + gamma * next_values * (1.0 - dones)
        - values
    )

    # Calculate advantages backwards
    def gae_step(gae, inputs):
        delta, done = inputs

        gae = (
            delta
            + gamma * gae_lambda * (1.0 - done) * gae
        )

        return gae, gae

    _, advantages = jax.lax.scan(
        gae_step,
        jnp.array(0.0),
        (deltas, dones),
        reverse=True
    )

    # Calculate value targets
    returns = advantages + values

    return advantages, returns

def evaluate_actions(model, model_params, observations, raw_actions,
                     action_scale):

    mean, log_std, values = model.apply(
        model_params,
        observations
    )

    std = jnp.exp(log_std)

    # Calculate Gaussian log probability
    log_prob = -0.5 * (
        ((raw_actions - mean) / std) ** 2
        + 2 * log_std
        + jnp.log(2 * jnp.pi)
    )

    log_prob = jnp.sum(log_prob, axis=-1)

    # Correct for tanh transformation
    normalized_actions = jnp.tanh(raw_actions)

    log_prob -= jnp.sum(
        jnp.log(1.0 - normalized_actions ** 2 + 1e-6),
        axis=-1
    )

    # Correct for action scaling
    log_prob -= jnp.sum(jnp.log(action_scale))

    return log_prob, values, log_std

def ppo_loss(model, model_params, batch, action_scale,
             clip_epsilon=0.2,
             value_coef=0.5,
             entropy_coef=0.01):

    observations, raw_actions, old_log_probs, advantages, returns = batch

    # Evaluate actions using current policy
    new_log_probs, values, log_std = evaluate_actions(
        model,
        model_params,
        observations,
        raw_actions,
        action_scale
    )

    # Calculate probability ratio
    ratio = jnp.exp(new_log_probs - old_log_probs)

    # Calculate clipped policy loss
    unclipped_loss = ratio * advantages

    clipped_ratio = jnp.clip(
        ratio,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon
    )

    clipped_loss = clipped_ratio * advantages

    policy_loss = -jnp.mean(
        jnp.minimum(unclipped_loss, clipped_loss)
    )

    # Calculate value loss
    value_loss = 0.5 * jnp.mean((values - returns) ** 2)

    # Calculate entropy
    entropy = jnp.mean(
        jnp.sum(
            log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e),
            axis=-1
        )
    )

    # Combine all losses
    total_loss = (
        policy_loss
        + value_coef * value_loss
        - entropy_coef * entropy
    )

    return total_loss, {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy
    }

def update_model(model, model_params, optimizer, opt_state, batch,
                 action_scale, clip_epsilon=0.2, value_coef=0.5,
                 entropy_coef=0.01):

    # Calculate loss and gradients only for model parameters
    loss_fn = lambda params: ppo_loss(
        model,
        params,
        batch,
        action_scale,
        clip_epsilon=clip_epsilon,
        value_coef=value_coef,
        entropy_coef=entropy_coef,
    )

    (loss, metrics), grads = jax.value_and_grad(
        loss_fn,
        has_aux=True
    )(model_params)

    # Calculate parameter updates
    updates, opt_state = optimizer.update(
        grads,
        opt_state,
        model_params
    )

    # Apply updates
    model_params = optax.apply_updates(
        model_params,
        updates
    )

    return model_params, opt_state, loss, metrics