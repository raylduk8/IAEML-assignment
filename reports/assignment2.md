# Assignment 2: Reinforcement Learning for the Robotaxi

**Student:** Alisa Safonova  
**Course:** Introduction to Artificial Intelligence and Machine Learning

## 1. Introduction

In Assignment 1 I implemented the robotaxi environment: a kinematic bicycle model, an extended observation space, and a reward function for reaching a destination while avoiding obstacles. Assignment 2 is about using that environment for reinforcement learning.

The first experiments did not work. A PPO agent trained from a random policy almost always drove into the static block or into a wall, and manual driving in the renderer showed the same problem. At first I blamed the speed of the car, because everything happens quickly at four map cells per second. After analysing the geometry, however, I found a more fundamental issue: the minimum turning radius of the car was larger than the free space available in several places of the map.

This report describes how I diagnosed and fixed that problem, how I set up the PPO experiments, and what results I obtained. The goal was not to build an optimal agent. The goal was to obtain a policy that reliably reaches the goal at least in the nominal task, and to understand which parts of the RL pipeline were responsible for the failures.

## 2. Experimental Setup

### 2.1 Environment and task

The experiments use map 1 from the original environment. It is a \(10 \times 20\) grid with a long static block, three horizontal moving obstacles, three vertical moving obstacles, a start at \((2, 1)\), and a goal at \((16, 1)\) in world coordinates. The car must leave the narrow corridor on the left, drive around the top of the static block, pass between the block and an inner wall, and finally approach the goal from above.

The environment is implemented in JAX and keeps the interface of `BaseEnv`: `init_params()`, `reset()`, `step()`, and `get_observation()`. The vehicle state contains the position, heading, speed, and simulation time. The observation is a 71-dimensional vector:

| Component | Dimension | Notes |
|---|---:|---|
| Distance to the reference path | 1 | Divided by 5 in the network input |
| Direction of the reference path | 2 | Unit vector |
| Collision rays | 64 | 32 rays \(\times\) 2 coordinates, divided by 5 |
| Speed | 1 | Divided by 2 |
| Distance to goal | 1 | Divided by 20 |
| Direction to goal | 2 | Unit vector |

The action is continuous and two-dimensional:

\[
a_t = [a, \delta]^\top,
\]

where \(a\) is acceleration and \(\delta\) is the steering angle. The policy outputs a tanh-squashed Gaussian action, which is then scaled to the environment limits. The action scale used during training is

\[
s = [a_{\max}, \delta_{\max}] = [2.0, 1.1].
\]

### 2.2 Vehicle dynamics tuning

The original parameters from Assignment 1 were:

| Parameter | Assignment 1 | Assignment 2 |
|---|---:|---:|
| Wheelbase \(L\) | 2.0 | 1.5 |
| Maximum speed | 4.0 | 2.0 |
| Maximum acceleration | 3.0 | 2.0 |
| Maximum steering angle | 0.6 | 1.1 |
| Rolling resistance | 0.1 | 0.1 |
| Simulation FPS | 60 | 60 |
| Maximum episode length | 1000 | 2500 |

The minimum turning radius of the kinematic bicycle model is

\[
R_{\min} = \frac{L}{\tan(\delta_{\max})}.
\]

With the Assignment 1 values this gives

\[
R_{\min} = \frac{2.0}{\tan(0.6)} \approx 2.92
\]

map cells. The free strip to the left of the static block is only two cells wide, so a U-turn there would require a diameter of about \(5.84\) cells. That is impossible. Even a simple right turn into the corridor above the block needs more space than was available. Reducing the speed alone does not change \(R_{\min}\), because the curvature of a kinematic bicycle is independent of speed. Speed only changes how quickly the car travels along that curvature.

With the new values,

\[
R_{\min} = \frac{1.5}{\tan(1.1)} \approx 0.76
\]

cells. A U-turn now needs about \(1.53\) cells of width, which fits into the two-cell corridor. Lowering the speed to 2.0 also gives the policy more control steps for the same distance, which makes the tight turns easier to learn.

### 2.3 Reference path

The original path planner is a dynamic-programming shortest-path planner on the discretized map. It is correct for a point-mass agent, but its output touches obstacle circles at exactly the collision radius. I measured the minimum distance from planned path points to obstacle centres and obtained exactly 1.0, which is the collision radius itself. Any tracking error therefore causes a collision. A bicycle cannot follow such a path.

For the RL experiments I replaced the shortest-path output with a smooth reference route for map 1. The route is built from line segments and circular arcs with radius 1.2, then resampled uniformly to 128 waypoints. It keeps a clearance of about 1.5 cells at the tight turn around the static block; the only narrower points are the start and the final approach, where the car drives along the map border at a distance of about one cell. The route is stored in the environment state and is not recomputed every second. The original planner can still be used for other maps by setting `use_reference_path=False` in the environment parameters.

This is a deliberate change to the environment rather than to the RL algorithm. Without it, the task is not reachable for the vehicle model, and RL cannot fix a physically infeasible route.

### 2.4 Reward function

The reward combines a terminal goal reward, a collision penalty, and dense shaping terms:

\[
R_t =
\begin{cases}
+100, & \text{goal reached},\\
-50, & \text{collision},\\
-10 + r_t^{\text{shape}}, & \text{time limit reached},\\
r_t^{\text{shape}}, & \text{otherwise},
\end{cases}
\]

where

\[
r_t^{\text{shape}} =
0.5\,(d_t - d_{t+1})
+ 2.0\,\Delta s_t
- 0.10\,d_t^{\text{path}}
+ 0.02\,\langle f_t, u_t \rangle
- 0.01.
\]

Here \(d_t\) is the Euclidean distance to the goal, \(\Delta s_t\) is the progress along the reference route in map cells, \(d_t^{\text{path}}\) is the distance to the route, \(f_t\) is the forward direction of the car, and \(u_t\) is the local direction of the route.

The route-progress term is essential. A pure distance-to-goal reward punishes the correct behaviour at the beginning of the episode: the car has to drive north, away from the goal, before it can go around the block. In my first runs the agent therefore learned to drive straight into the block and collect collisions. The route term rewards the detour, the path-distance term keeps the car near the safe route, and the alignment term rewards pointing in the direction of travel.

### 2.5 PPO model

The policy and value function share a two-layer MLP with 128 hidden units per layer and ReLU activations. The actor outputs the mean of a Gaussian over the two raw action components. The log standard deviation is a separate learnable parameter vector. The critic outputs a scalar state value.

For a raw action \(z\), the executed action is

\[
a = \tanh(z) \odot s,
\]

where \(s\) is the action scale. The log probability includes the tanh correction and the scaling correction:

\[
\log \pi(a \mid o)
=
\sum_i \left[
-\frac{(z_i-\mu_i)^2}{2\sigma_i^2}
-\log \sigma_i
-\frac{1}{2}\log(2\pi)
-\log(1-\tanh(z_i)^2)
-\log s_i
\right].
\]

The PPO objective is the usual clipped surrogate objective:

\[
L^{\text{policy}} =
-\mathbb{E}\left[
\min\left(
\rho_t \hat{A}_t,\;
\text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t
\right)
\right],
\]

with

\[
\rho_t = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}.
\]

The value loss is

\[
L^{\text{value}} = \frac{1}{2}\mathbb{E}\left[(V_\theta(o_t)-\hat{R}_t)^2\right],
\]

and the total loss is

\[
L = L^{\text{policy}} + 0.5 L^{\text{value}} - c_{\text{ent}} \mathcal{H}.
\]

Advantages are estimated with generalized advantage estimation:

\[
\delta_t = r_t + \gamma V(o_{t+1}) - V(o_t),
\]

\[
\hat{A}_t = \delta_t + \gamma\lambda(1-d_t)\hat{A}_{t+1}.
\]

The main hyperparameters are listed below.

| Hyperparameter | Value |
|---|---:|
| Rollout length | 256 steps |
| Minibatch size | 64 |
| PPO epochs per rollout | 1 |
| Learning rate | \(3 \times 10^{-5}\) |
| Optimizer | Adam, gradient norm clipped to 0.5 |
| Discount factor \(\gamma\) | 0.99 |
| GAE parameter \(\lambda\) | 0.95 |
| Clipping parameter \(\epsilon\) | 0.05 |
| Value coefficient | 0.5 |
| Entropy coefficient | 0.0 |
| Initial policy log standard deviation | -3.0 |
| Random seed | 0 |

### 2.6 Behaviour-cloning warm start

A randomly initialized policy almost never reaches the goal on this map. The first turn is narrow, and a random Gaussian policy usually leaves the route before it has seen enough reward to learn. To make the experiment practical I used a rule-based expert to collect demonstrations and pre-trained the policy mean with behaviour cloning. This is a standard way to improve exploration; the final agent is still the PPO policy, not the expert.

The expert follows the reference route with a Stanley controller and brakes when a moving obstacle is close in front. I collected 24 demonstration episodes with randomized initial states and randomized phases of the moving obstacles. Small action noise was added during collection so that the dataset also contained recovery states. The final dataset contained 34,861 transitions.

Behaviour cloning minimizes

\[
L^{\text{BC}} = \mathbb{E}\left[\lVert \mu_\theta(o) - z^{\text{expert}} \rVert^2\right],
\]

where \(z^{\text{expert}}\) is the inverse-tanh of the scaled expert action. I used 3,000 Adam steps with learning rate \(10^{-3}\) and batch size 256. The resulting policy reached the goal deterministically in 1,827 steps. I then set the policy log standard deviation to -3.0 and fine-tuned with PPO.

## 3. Results

### 3.1 Evaluation protocol

The environment reset is deterministic, so every evaluation episode starts from the same state. I evaluate the mean action of the policy, which is the standard deterministic evaluation for a Gaussian policy. An episode is a success if the final distance to the goal is below 1.0, a collision if the terminal reward is the collision penalty, and a timeout otherwise. The maximum episode length is 2,500 steps.

### 3.2 Behaviour cloning

The cloned policy reached the goal in all five repeated evaluations:

| Policy | Successes | Collisions | Timeouts | Steps | Return |
|---|---:|---:|---:|---:|---:|
| Behaviour cloning | 5/5 | 0/5 | 0/5 | 1,827 | +127.84 |

Because the reset is deterministic, the five episodes are identical; the result shows that the checkpoint and evaluation pipeline are reproducible, not that the policy is robust to arbitrary initial states.

### 3.3 PPO fine-tuning

PPO was fine-tuned for 60 updates from the behaviour-cloning checkpoint. Evaluation was performed every 10 updates. The fastest successful checkpoint was selected for the final model. The evaluation results are shown below.

| Update | Success | Steps | Return | Distance to goal |
|---:|:---:|---:|---:|---:|
| 0 (BC) | yes | 1,827 | +127.84 | 0.99 |
| 10 | yes | 1,821 | +127.60 | 0.99 |
| 20 | yes | 2,497 | +127.69 | 1.00 |
| 30 | yes | 1,972 | +131.68 | 0.99 |
| 40 | yes | 2,341 | +133.26 | 1.00 |
| 50 | yes | 2,440 | +132.82 | 1.00 |
| 60 | yes | 2,021 | +131.88 | 1.00 |

The best checkpoint was obtained after 10 PPO updates. It reaches the goal in 1,821 steps, slightly fewer than the behaviour-cloning policy. Later updates remain successful in the evaluation, although the episode length varies. This is expected: the shaped return rewards route progress, and a slower policy can accumulate more shaping reward without being better at the actual task. For this reason I selected the checkpoint by successful episode length, not by the shaped return.

The final agent is stored in `artifacts/robotaxi_ppo.msgpack`. The behaviour-cloning initialization is stored in `artifacts/robotaxi_bc.msgpack`. The checkpoint from the last update, `artifacts/robotaxi_ppo_final.msgpack`, is also successful; it reaches the goal in 2,021 steps.

### 3.4 Video

A recording of the best policy is available at:

**Video:** [robotaxi_demo.webm](robotaxi_demo.webm)

The video shows the car leaving the start corridor, turning around the static block, waiting for the vertical moving obstacles to pass, descending between the block and the inner wall, and reaching the goal. Red rays show the collision sensors, blue is the planned reference route, the blue circle is the agent, and the green circle is the goal.

![Final frame of the successful episode](robotaxi_final_frame.png)

## 4. Computational Optimizations

The implementation uses several optimizations that are relevant on a CPU-only machine:

1. **JIT-compiled environment and networks.** The environment functions, policy, value function, and PPO loss are compiled with `jax.jit` or `equinox.filter_jit`. Environment parameters are static arguments, so they are baked into the compiled functions.

2. **Scan instead of Python loops.** The rollout is collected with `jax.lax.scan`, and GAE is computed with a reverse `jax.lax.scan`. This keeps the whole 256-step rollout on the device and avoids thousands of Python-level dispatches.

3. **Vectorized perception.** Rays are generated with `jax.vmap`, and ray-circle intersections are computed for all rays and obstacles at once with broadcasting. I use 32 rays and all obstacles in a single vectorized operation.

4. **Auto-reset in the compiled step.** The `AutoResetWrapper` uses `jax.lax.cond` to reset the environment without a Python-side `if`, so vectorized rollouts do not synchronize with the host at episode boundaries.

5. **No pathfinding in the inner loop.** In Assignment 1 the path was recomputed every second with a dynamic-programming planner. That planner is expensive and, more importantly, produced a path that the car cannot follow. With the fixed reference route, `step()` only performs collision checks, ray casting, and the bicycle update. The route is computed once during `init_params`.

6. **Normalized observations.** The observation components are scaled to roughly \([-1, 1]\). This stabilizes the value function and made learning noticeably more reliable than feeding distances and speed with very different magnitudes.

7. **Behaviour cloning as a sample-efficiency optimization.** PPO from scratch failed to find the route. Cloning the expert gives a useful initial state distribution, after which PPO needs only a small number of updates. The complete experiment uses about 35k demonstration transitions and 15k PPO environment steps, which is small for a continuous-control task.

8. **Minibatched PPO updates.** A rollout of 256 steps is split into four minibatches of 64 transitions, and one PPO epoch is performed per rollout. Gradient clipping prevents occasional large updates from destroying the policy.

A full PPO update (256 environment steps plus four gradient steps) took about 2.5-3 seconds on the CPU used for the experiments. The whole fine-tuning run of 60 updates took about three minutes.

## 5. Difficulties and Reflection

### 5.1 The map was not feasible for the vehicle model

The most important difficulty was not the RL algorithm. It was the geometry. The original maps were designed for the point-mass agent of `BaseEnv`, which can change direction instantly. With a wheelbase of 2.0 and a maximum steering angle of 0.6, the car needs almost six cells to turn around, while the corridor next to the static block is two cells wide. No reward function or PPO hyperparameter can fix that. I first tried changing only the speed, which did not help, because the minimum turning radius depends on the wheelbase and steering angle, not on the speed. After computing \(R_{\min}\), I changed the dynamics to a shorter wheelbase and a larger steering range. The speed reduction then became useful for control precision rather than for feasibility.

### 5.2 The planned path touched the obstacles

Even after making the car manoeuvrable, the original shortest path still caused collisions. The path planner minimizes path length and does not include the vehicle radius. I measured the clearance of the path from the obstacle centres: the smallest value was exactly 1.0, the collision radius. The car was therefore driving on the boundary of the obstacles. I replaced the path with a smooth route that keeps about 1.5 cells of clearance at the critical turns and follows the geometry of the free space. This made the task solvable.

### 5.3 Reward shaping changed the learned behaviour

My first PPO runs used only distance-to-goal progress and a collision penalty. The agent learned to drive into the block, because the correct detour temporarily increases the distance to the goal. Adding route progress as the main dense signal fixed this. I also had to increase the collision penalty relative to the step reward: with a small penalty, the agent accepted collisions to make a little progress. The final collision penalty is -50, while the goal reward is +100.

### 5.4 PPO fine-tuning was unstable

The first fine-tuning attempt used the default PPO settings (learning rate \(3 \times 10^{-4}\), four epochs, entropy bonus 0.01, log standard deviation -1.0). It destroyed the cloned policy within 40 updates: the agent started colliding or timing out even though the initial checkpoint was successful. This is a case of catastrophic forgetting during policy optimization: the cloned policy is a narrow, successful solution, and large policy steps move it out of the successful region.

I addressed this by using a much smaller learning rate (\(3 \times 10^{-5}\)), one PPO epoch, a tighter clipping range (0.05), no entropy bonus, and a very small initial exploration standard deviation (\(\log \sigma = -3.0\)). These settings keep PPO close to the demonstration policy while still allowing the value function and the policy mean to improve. I also evaluate every 10 updates and keep the fastest successful checkpoint, which is a simple form of model selection.

### 5.5 Behaviour cloning and recovery states

Behaviour cloning alone can suffer from compounding errors: once the policy deviates from the expert trajectory, it may never see the states that the expert would visit. I reduced this by starting demonstrations from random route points, perturbing the initial position and heading, randomizing the phases of the moving obstacles, and adding action noise during data collection. The cloned policy still succeeds in the nominal task, and PPO fine-tuning preserves that behaviour.

### 5.6 Limitations

The final agent is not a general robotaxi controller. It is tuned for map 1 and for a fixed reference route, and the evaluation is deterministic. The moving obstacles are handled partly by the expert demonstrations and partly by PPO; I did not run a large randomized evaluation. The reference route is hand-designed rather than produced by a clearance-aware planner. A more principled solution would be to generate such routes automatically with inflated obstacle costs, train on several maps, and evaluate with randomized starts and obstacle phases. Another limitation is that the policy is selected by successful episode length on a single deterministic episode, which can overfit to one scenario.

## 6. Reproduction

The repository contains the trained checkpoints:

- `artifacts/robotaxi_bc.msgpack` - behaviour-cloning initialization.
- `artifacts/robotaxi_ppo.msgpack` - best PPO checkpoint (update 10).
- `artifacts/robotaxi_ppo_final.msgpack` - checkpoint from the last PPO update.

Install the dependencies:

```bash
pip install -r requirements.txt
```

Collect demonstrations and run behaviour cloning:

```bash
PYTHONPATH=src python pretrain_bc.py
```

Fine-tune PPO from the cloned policy:

```bash
PYTHONPATH=src python train.py \
    --updates 60 \
    --eval-every 10 \
    --epochs 1 \
    --learning-rate 3e-5 \
    --entropy-coef 0.0 \
    --clip-epsilon 0.05 \
    --log-std -3.0 \
    --init-checkpoint artifacts/robotaxi_bc.msgpack \
    --log reports/training_log.csv \
    --checkpoint artifacts/robotaxi_ppo.msgpack
```

Evaluate the checkpoint:

```bash
PYTHONPATH=src python eval.py \
    --checkpoint artifacts/robotaxi_ppo.msgpack \
    --episodes 5
```

Record the video:

```bash
PYTHONPATH=src python record_video.py \
    --checkpoint artifacts/robotaxi_ppo.msgpack \
    --output reports/robotaxi_demo.webm
```

The video script uses the GStreamer command-line tools (`gst-launch-1.0`, `pngdec`, `vp8enc`, and `webmmux`). If they are not installed, the script keeps the rendered PNG frames in `artifacts/video_frames` so that they can be encoded separately.

The environment can also be driven manually:

```bash
PYTHONPATH=src python src/main.py
```

The keyboard controls are W / Up Arrow for acceleration, S / Down Arrow for braking, and A / D or the left / right arrows for steering. All experiments use the random seed 0; the environment, the demonstration collection, and the PPO updates are deterministic. The code was tested on CPU with Python 3.12, JAX 0.12.1, Flax 0.12.12, Optax 0.2.9, and Equinox 0.13.8.

## 7. Conclusion

This assignment showed me that RL failures are not always caused by the learning algorithm. In this task the vehicle dynamics and the planned path made the environment effectively infeasible, and no amount of PPO tuning could compensate for that. After adjusting the bicycle model, replacing the boundary-touching shortest path with a clearance-aware reference route, and rewarding progress along that route, the task became solvable.

The final agent is a PPO policy initialized by behaviour cloning. It reaches the goal in 1,821 steps, and every evaluation checkpoint during the 60-update fine-tuning run was successful. The exploration was stable only with small PPO steps and a small initial exploration scale, which was an important practical lesson about fine-tuning a policy that is already successful but fragile.

---

**Student:** Alisa Safonova  
**Assignment:** IAEML - Assignment 2
