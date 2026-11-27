# Assignment 1

**Student:** Alisa Safonova, a.safonova@innopolis.university

## 1. Vehicle Model

For this assignment, I developed a motion model for a robotaxi agent using the kinematic bicycle model—a simplified geometric representation of a four-wheeled vehicle’s movement. In this model, the left and right wheels on each axle are consolidated into a single central wheel. This approach facilitates implementation by abstracting away complex physical dynamics, while still allowing for the calculation of parameters such as acceleration and steering, thereby maintaining realistic vehicle motion.

### State and actions

The vehicle state includes its position $(x, y)$, speed $v$, heading angle $\theta$, and simulation time $t$. In the code, the heading is stored as a forward direction vector:

$d = [\cos(\theta), \sin(\theta)]$

The environment also stores the goal, obstacles, and the path.

The agent receives two continuous actions: acceleration $a$, which makes the car speed up or slow down and steering angle $\delta$, which controls how the car turns.

The actions are limited to fixed ranges. The initial parameters used for assignment were:

| Parameter | Value |
|---|---:|
| Wheelbase | 2.0 |
| Maximum speed | 4.0 |
| Maximum acceleration | 3.0 |
| Maximum steering angle | 0.6 |
| Rolling resistance | 0.1 |
| Simulation FPS | 60 |

> Note: These are the initial settings for the first assignment. During the second assignment, they were modified to make the vehicle easier to handle in narrow sections.

### Vehicle movement

The simulation step is $\Delta t = 1 / FPS$. At each step, the environment updates the velocity:

$v_{t+1} = v_t + (a_t - c_r*v_t)*\Delta t$

Here, $c_r$ is the rolling resistance coefficient. It slows the vehicle down when no acceleration is applied. The speed is constrained to a range from zero to a maximum value, meaning the vehicle cannot move in reverse. Then the heading and position are then updated, using this formulas:

$\theta_{t+1} = \theta_t + (\frac{v_{t+1}}{L})*\tan(\delta_t)*\Delta t$

$x_{t+1} = x_{t} + v_{t+1}*\cos(\theta_{t+1})*\Delta t$

$y_{t+1} = y_{t} + v_{t+1}*\sin(\theta_{t+1})*\Delta t$

## 2. Observation Space

An observation space is information that an agent receives before choosing an action. I have added details about the vehicle and the goal, while retaining the perception features from the original environment:

| Observation | Meaning |
|---|---|
| Distance to path | How far the car is from the planned path |
| Direction of path | Direction of the next path segment |
| Collision rays | Information about nearby obstacles |
| Speed | Current vehicle speed |
| Distance to goal | Distance from the car to the destination |
| Direction to goal | Direction from the car to the destination |

The direction to the goal is the normalized vector from the car to the destination: is $d_goal = \sqrt{((x_{goal} - x)^2 + (y_{goal} - y)^2)}$

The environment combines all observation values into one vector using the `as_vector()` method. This vector can be passed to a reinforcement learning model.

## 3. Reward Function

The reward encourages the car to reach the destination and avoid collisions. The original Assignment 1 reward was: $R_t = 100$ when the goal is reached, $R_t = -10$ when a collision occurs, $R_t = d_t - d_{t+1} - 0.01$ during normal movement, where $d_t$ and $d_{t+1}$ are the distances to the goal before and after the movement.

The small step penalty encourages it not to waste time. Reaching the goal gives a large positive reward, while a collision gives a penalty.

> Note: Subsequently, I modified the reward and penalty system for the agent in assignment 2, as a more in-depth approach was required. A description of this new reward system can be found in the report for assignment 2.

## 4. Envirinment and Testing

The environment is implemented in the file `src/env/robotaxi.py`. The `RobotaxiEnv` class inherits from `BaseEnv`, which allows for the reuse of existing mechanisms: map setup, obstacle handling, pathfinding, collision checking, and ray-based perception. The new environment adds the vehicle speed, acceleration and steering controls, vehicle movement, and the extended observation.

At each step, the agent reads the acceleration and steering inputs, then updates its speed, heading, and position; it moves dynamic obstacles and updates the simulation time, checks for a goal, a collision, or a time limit, and finally calculates the reward and generates the next observation.

I also changed the simulation controls to ones that are more comfortable for me; now, the controls use the standard WASD layout, where 'W' and 'S' are for moving forward and braking, while 'A' and 'D' are for turning left and right, respectively.

I’ve completed all three maps, which you can take a look at here: [screencast.mp4](screencast.mp4)

## 5. Limitations and Reflextion

This is a simplified model of agent movement, which means certain aspects are inaccessible to the agent. For instance, the agent cannot move backward—a limitation that proved inconvenient even during manual control (when I was navigating the maps myself), forcing me to replay one of the maps several times. As for the agent, while it does have a system of rewards and penalties, it is extremely basic. At one point, while working on the task, I experimented with different vehicle parameters, including speed, acceleration, and rolling resistance—to the extent that the agent would skid, making collisions with walls unavoidable. The reward and penalty system, however, does not account for factors like the steering angle that might cause the agent to skid and crash into an obstacle; As a result, the agent has limited information about some aspects of its own movement, which can make it harder to avoid certain collisions. For the second assignment, I adjusted the vehicle parameters and the reward function, and also added a safer reference route for the map used during training. These changes are described in the second report.

This assignment wasn’t particularly difficult, as it didn’t involve training a model—it was simply a matter of creating an environment for a robotaxi. I don’t have much to say about it; the formulas I chose were straightforward, as was the dynamics model for the agent. It was the second assignment that really tested my nerves, as it required refining absolutely everything I had done in the first one.