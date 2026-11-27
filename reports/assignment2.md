# Assignment 2

**Student:** Alisa Safonova, a.safonova@innopolis.university

## 1. Goal and Initial Problems

In the first assignment, I implemented the environment and the dynamic motion model, and in this one, I used them to train an agent using Proximal Policy Optimization (PPO).


## 2. Environment Changes

Some parameters had to be adjusted to allow the agent to be more flexible and to manage its actions with greater maneuverability:

| Parameter | assignment 1 | assignment 2 |
|---|---:|---:|
| Wheelbase | 2.0 | 1.5 |
| Maximum speed | 4.0 | 2.0 |
| Maximum acceleration | 3.0 | 2.0 |
| Maximum steering angle | 0.6 | 1.1 |
| Rolling resistance | 0.1 | 0.1 |
| Simulation FPS | 60 | 60 |

The turning radius is now smaller than it was before. Using the formula $R_{min} = \frac{L}{\tan(\delta_{max})}$, I calculated that the radius has changed from 2.92 map cells to 0.76 cells. The lower maximum speed also gave the agent more time to adjust its steering.

### Reference route

Map 1 is used in the experiments. The original path-planning algorithm finds the shortest route for an agent capable of changing its direction of motion instantaneously. Some points along this route were located only one cell away from the centers of obstacles—a distance equal to the collision radius. Consequently, there was virtually no margin for error when following the trajectory.

For Map 1, I created a fixed reference route consisting of straight-line segments and circular arcs with a radius of 1.2 cells. This route was discretized into 128 points and stored within the environment state; it is not recalculated during an episode. For other maps, the environment continues to use the original path-planning algorithm.

The route was designed with the vehicle's movement constraints in mind, providing more clearance around static obstacles. This is a specific, manually crafted solution tailored to this particular map, rather than a universal path-planning algorithm.

### Reward function

The final reward is composed of several individual components: +100 for reaching the goal, -50 for a collision, and -10 for reaching the time limit. During movement, the reward is calculated using the formula: 

$r_{shape} = 0.5*(d_t - d_{t+1}) + 2.0*\Delta s - 0.10*d_{path} + 0.02*(f*u) - 0.01$

Where $d_t - d_{t+1}$ measures whether the car moved closer to the goal, $\Delta s$ is the progress along the reference route, $d_{path}$ is the distance from the car to the route, $f*u$ measures whether the car is pointing in the direction of the route, $0.01$ is a small penalty for each step.

The component responsible for progress along the route is important because the vehicle must first move away from its target in order to navigate around an obstacle. The component related to the distance from the path encourages the vehicle to stay closer to the route, while the component responsible for orientation ensures it faces in the desired direction.

## 3. Training Method

### Behavior Cloning

Training a Proximal Policy Optimization (PPO) algorithm from scratch—starting with a random policy—proved inefficient: the agent frequently collided with obstacles before it could learn the full route. To provide PPO with a better starting point, I first trained a policy to imitate the actions of an expert agent that operates based on simple, rule-based logic. This expert follows a predefined route using a Stanley controller and slows down when approaching moving obstacles. I collected 24 demonstration episodes, varying the starting positions and the movement phases of the obstacles; I also introduced slight noise into the expert’s actions to ensure the training dataset included scenarios that required trajectory adjustments.

The dataset consisted of 34,861 transitions. Using the behavior cloning method, a neural network was trained to predict the expert’s actions based on the observed data. The resulting policy reached the goal in 1,827 steps during a test run. The behavior cloning script saves this policy to a file named `artifacts/robotaxi_bc.msgpack`. Before beginning the PPO training process, the script sets the initial log-standard deviation of the policy to -3.0, which limits exploration of the environment during the initial phase of further training.

### PPO Model

The actor and the critic share a neural network architecture consisting of two hidden layers, each with 128 neurons and ReLU activation functions. The actor predicts an action distribution modeled as a Gaussian distribution. The resulting action value is passed through a `tanh` function and scaled to fit the allowable ranges for acceleration and steering angle. The critic evaluates the quality of the current state. PPO updates the policy using an objective function that incorporates specific constraints. This limits the magnitude of strategy changes in a single update step, preventing overly drastic alterations to a strategy that is already performing well.

### Results

Every evaluation employs the same map and begins with the same initial state for both the agent and the environment. An episode is counted as successful if the agent reaches a distance of less than 1.0 from the target.

The PPO results at each evaluation point were:

| Checkpoint | Success | Steps | Return | Final distance |
|---|:---:|---:|---:|---:|
| Behaviour cloning | Yes | 1,827 | +127.8 | 0.990 |
| PPO update 10 | Yes | 1,821 | +127.60 | 0.991 |
| PPO update 20 | Yes | 2,497 | +127.69 | 0.998 |
| PPO update 30 | Yes | 1,972 | +131.68 | 0.995 |
| PPO update 40 | Yes | 2,341 | +133.26 | 0.999 |
| PPO update 50 | Yes | 2,440 | +132.82 | 0.997 |
| PPO update 60 | Yes | 2,021 | +131.88 | 0.999 |

The best checkpoint was selected based on the number of steps and then saved to `artifacts/robotaxi_ppo.msgpack`. The checkpoint from the final update is saved separately as `artifacts/robotaxi_ppo_final.msgpack`.

I also recorded a video of an agent playing through map 1: [robotaxi_demo.mp4](robotaxi_demo.mp4)

To speed up experiments, I leveraged several JAX features: the environment’s `reset()` and `step()` functions utilize `jax.jit`, while trajectory collection (rollouts) and the calculation of the advantage function are performed using `jax.lax.scan` instead of long Python loops.

## 4. Limitations and Reflexion

This assignment has completely fried my brain. Maybe I’m just stupid or something, but either way, I couldn’t get the agent to successfully complete all the maps—maps 0 and 2 remained unfinished.

Initially, the agent refused to move at all. I tried adjusting the reward and penalty parameters, assuming that the agent might have simply learned not to move whatsoever in order to avoid penalties. But no matter how I tweaked the parameters, nothing changed. And yet, that’s not the most important thing. At one point, I got completely mixed up with the coordinates. I was still using the provided control scheme instead of WASD: the right arrow moved the agent forward, the left arrow acted as a brake, and the up and down arrows handled turning. Since the initial coordinate system was so counterintuitive, it messed up my subsequent work—during training, I could see that the agent was supposed to move along the Y-axis, but it was moving along the X-axis instead. (Just realized that I probably had the agent facing the wrong way, so he didn't have any room to maneuver laterally along the route.)

Another problem was that even after training, the results remained inconsistent. On one occasion, I ran the training with the parameters `num_envs = 256`, `num_steps = 128`, and `total_timesteps = 10,000,000`. This didn’t change anything either: on one map, the agent would simply stand still, while on another, it would constantly crash. There was also a time when I accidentally added an extra zero—setting the timesteps to one hundred million—and went off to the gym; when I returned, it was still training, so, feeling frustrated, I just killed the process entirely. By that point, I had already been trying to solve the assignment for two days straight, without using any LLMs.

I couldn’t manage to fix all of it, so I scrapped the entire project and started over, keeping only the work I had managed to cobble together during the first assignment and turned to behavior cloning—training the agent on expert demonstrations first, and then using PPO for further training.

So, from this point on, I decided to turn to my dear friends for help—and, I won’t hide it, to neural networks as well. As I mentioned earlier, in my initial attempts, I tried to get the agent to learn how to control a robotaxi on its own. However, following a turning point—both in terms of my mental health and my progress on the assignment—I shifted my approach: I began by training the agent on demonstrations of expert behavior using behavior cloning, and subsequently fine-tuned it via PPO. The training process was divided into two stages: behavior cloning and PPO fine-tuning. In the first stage, an expert controller based on the Stanley Controller was implemented; it was capable of following a given reference route and making necessary steering adjustments. A neural network was then trained to predict the expert’s actions based on observations—essentially learning to replicate an existing control strategy rather than discovering the correct behavior from scratch. In the second stage, the weights obtained from the first phase served as the starting point for PPO. Instead of beginning with a completely random policy, PPO fine-tuned an already-trained agent. This significantly simplified the learning process: the agent already possessed a general understanding of how to follow a route, while PPO was able to refine its behavior based on rewards and interactions with the environment.

And despite all this, the only thing I managed to achieve was completing a single map—the very one I used for training (the other two were for testing)! To be fair, though, I previously had no results at all. I had naively assumed that if an agent were trained on one map—which was clearly similar to the other two—it would also successfully navigate those other two. It turns out I should have trained the agent on all three maps.

Ultimately, after finally uploading the assignment to GitHub, I decided to compare my results with a friend’s (here is a link to her repo—as I was asked to provide links to anyone I consulted with while completing the assignment: https://github.com/Arafnel/IAEML-assignment/tree/Submission). The difference in her implementation was that the agent was trained on all three maps—a single shared policy was used to gather experience from all three environments. You could say that this was the primary limitation in my own work. I also noticed in her videos that her agent’s movement is extremely simple, whereas my agent’s movement feels more... physical, perhaps. In short, I could easily incorporate this into my own architecture, but, honestly, I’m just tired now.









