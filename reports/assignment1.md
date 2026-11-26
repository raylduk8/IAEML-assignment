# Assignment 1: Robotaxi Environment

**Student:** Alisa Safonova  
**Course:** Introduction to Artificial Intelligence and Machine Learning

## 1. Introduction

The goal of this assignment was to implement a custom environment for a robotaxi agent using JAX. The environment should simulate a vehicle moving through a map, avoiding obstacles, and reaching a specified destination.

The original environment provided basic functionality, including map generation, obstacle handling, pathfinding, collision detection, and ray-based perception. However, its movement model was relatively simple: the agent could directly change its position using a movement vector.

For this assignment, I extended the original environment by introducing a more realistic vehicle model. Instead of directly controlling the position, the agent now controls the vehicle through acceleration and steering angle.

The main objectives of the implementation were:

- Implement a vehicle dynamics model.
- Define an appropriate action space.
- Extend the observation space with information about the vehicle and its destination.
- Design a reward function that encourages the agent to reach the goal while avoiding collisions.
- Integrate the new environment with the existing simulation and visualization tools.

## 2. Vehicle Dynamics Model

### 2.1. Choice of the Model

For the vehicle dynamics, I selected the **Kinematic Bicycle Model**.

This model represents a vehicle as a simplified bicycle, where the two front wheels are treated as one wheel and the two rear wheels are treated as another. It provides a relatively simple way to simulate vehicle movement while considering its speed and steering direction.

The model was selected because it is computationally efficient and suitable for reinforcement learning environments. It also provides more realistic movement than directly changing the agent's position.

### 2.2. State Space

The vehicle state contains the following information:

- \(x\): horizontal position of the vehicle.
- \(y\): vertical position of the vehicle.
- \(v\): current vehicle speed.
- \(\theta\): vehicle heading angle.
- \(t\): current simulation step.

The environment also maintains additional information inherited from the original implementation, such as the goal position, static obstacles, moving obstacles, and the calculated path.

The vehicle's forward direction is represented by a two-dimensional vector:

\[
d =
\begin{bmatrix}
\cos(\theta) \\
\sin(\theta)
\end{bmatrix}
\]

This vector determines the direction in which the vehicle moves.

### 2.3. Action Space

The action space is continuous and contains two values:

\[
a_t =
\begin{bmatrix}
a \\
\delta
\end{bmatrix}
\]

Where:

- \(a\) is the acceleration command.
- \(\delta\) is the steering angle.

The acceleration controls whether the vehicle speeds up or slows down. The steering angle controls the direction of the vehicle.

Both values are limited to predefined ranges to prevent unrealistic control inputs.

The current implementation uses the following parameters:

| Parameter | Value |
|---|---:|
| Wheelbase | 2.0 |
| Maximum speed | 4.0 |
| Maximum acceleration | 3.0 |
| Maximum steering angle | 0.6 |
| Rolling resistance coefficient | 0.1 |
| Simulation FPS | 60 |

### 2.4. Vehicle Movement Equations

The vehicle movement is calculated using the Kinematic Bicycle Model.

First, the speed is updated:

\[
v_{t+1} =
v_t + (a_t - c_r v_t)\Delta t
\]

Where:

- \(v_t\) is the current speed.
- \(a_t\) is the acceleration command.
- \(c_r\) is the rolling resistance coefficient.
- \(\Delta t\) is the simulation time step.

The rolling resistance term reduces the vehicle speed over time. This prevents the vehicle from maintaining its speed indefinitely when no acceleration is applied.

The resulting speed is limited to the range:

\[
0 \leq v_{t+1} \leq v_{\max}
\]

Next, the heading angle is updated:

\[
\theta_{t+1} =
\theta_t +
\frac{v_{t+1}}{L}
\tan(\delta_t)\Delta t
\]

Where \(L\) is the wheelbase of the vehicle.

Finally, the vehicle position is updated:

\[
x_{t+1} =
x_t + v_{t+1}\cos(\theta_{t+1})\Delta t
\]

\[
y_{t+1} =
y_t + v_{t+1}\sin(\theta_{t+1})\Delta t
\]

These equations allow the vehicle to accelerate, slow down, and change its heading gradually.

The implementation also limits the steering angle and acceleration to their predefined maximum values.

One simplification in the current model is that the vehicle cannot move backwards. Negative acceleration reduces its speed, but the minimum speed is zero.

## 3. Observation Space

The observation space provides the information available to the agent when making decisions.

I extended the original observation space while preserving its existing perception features.

The final observation contains:

| Observation | Description |
|---|---|
| Distance to path | Distance between the vehicle and the planned path. |
| Direction of path | Direction vector of the next path segment. |
| Collision rays | Ray-based information about nearby obstacles. |
| Speed | Current vehicle speed. |
| Distance to goal | Distance between the vehicle and the destination. |
| Direction to goal | Normalized vector pointing towards the destination. |

The distance to the goal is calculated as:

\[
d_{\text{goal}} =
\sqrt{(x_g-x)^2+(y_g-y)^2}
\]

The direction to the goal is:

\[
\vec{g} =
\frac{
\begin{bmatrix}
x_g-x \\
y_g-y
\end{bmatrix}
}{
d_{\text{goal}}+\epsilon
}
\]

Where \(\epsilon\) is a small constant used to avoid division by zero.

The collision rays are inherited from the original environment. They provide information about the positions of nearby obstacles and help the agent detect possible collisions.

The observation components are combined into a single vector using the `as_vector()` method. This makes the observation suitable for use as input to a reinforcement learning model.

## 4. Reward Function

The reward function is designed to encourage the vehicle to reach its destination while avoiding obstacles.

I used a combination of goal-based, collision-based, and progress-based rewards.

The reward is defined as:

\[
R_t =
\begin{cases}
100, & \text{if the goal is reached} \\
-10, & \text{if a collision occurs} \\
d_t-d_{t+1}-0.01, & \text{otherwise}
\end{cases}
\]

Where:

- \(d_t\) is the distance to the goal before the movement.
- \(d_{t+1}\) is the distance to the goal after the movement.
- \(0.01\) is a small penalty for each ordinary simulation step.

Each part has a specific purpose:

**Goal reward (+100):**  
A large positive reward is given when the vehicle reaches the destination. This makes completing the task the main objective.

**Collision penalty (-10):**  
A negative reward is given when the vehicle collides with an obstacle. This encourages the agent to avoid dangerous situations.

**Progress reward:**  
The difference between the previous and current distance to the goal rewards the agent for moving closer to its destination. If the vehicle moves away from the goal, this value becomes negative.

**Step penalty (-0.01):**  
A small penalty is applied during normal movement. It encourages the agent to complete the task without unnecessary delays.

This reward function provides more frequent feedback than a purely sparse reward function, where the agent receives a positive reward only after reaching the destination.

## 5. Environment Integration

The new environment was implemented in a separate file:

`src/env/robotaxi.py`

The `RobotaxiEnv` class inherits from the original `BaseEnv` class.

This approach allows the implementation to reuse existing functionality instead of duplicating it.

The main components inherited from the original environment include:

- Map initialization.
- Static and moving obstacle management.
- Pathfinding.
- Collision detection.
- Ray-based perception.

The new environment introduces its own parameters, vehicle state, observation structure, and movement logic.

The `step()` method is responsible for updating the vehicle state. During each simulation step, it:

1. Receives acceleration and steering commands.
2. Updates the vehicle speed.
3. Calculates the new heading angle.
4. Updates the vehicle position.
5. Moves dynamic obstacles.
6. Updates the simulation time.
7. Checks whether the goal has been reached, a collision has occurred, or the time limit has expired.
8. Calculates the reward.
9. Generates the new observation.

The existing `AutoResetWrapper` is also used to reset the environment after an episode finishes.

### Visualization and Manual Testing

The original Pygame renderer was adapted to support the new action space.

The keyboard controls were changed to represent acceleration and steering instead of direct movement:

- W / Up Arrow: accelerate.
- S / Down Arrow: decelerate.
- A / Left Arrow: steer left.
- D / Right Arrow: steer right.

This allowed me to manually test the vehicle dynamics and check whether the vehicle responds correctly to different control inputs.

## 6. Challenges and Solutions

One of the main challenges was adapting the original environment to a vehicle-based movement model.

The original implementation allowed the agent to move directly in a selected direction. However, a vehicle cannot instantly change its position or heading. Its movement depends on its current speed, acceleration, and steering angle.

To solve this problem, I introduced a separate vehicle state containing the current speed and implemented the Kinematic Bicycle Model.

Another challenge was adapting the existing visualization system. The original keyboard controls generated a two-dimensional movement vector, which was no longer compatible with the new action space.

I modified the keyboard input function to generate acceleration and steering commands instead.

I also extended the observation structure while preserving the original perception features. This allowed the new environment to reuse existing functionality such as pathfinding and collision detection.

Finally, I tested the environment through the Pygame interface. Manual testing confirmed that the vehicle could be controlled using acceleration and steering inputs and that the new movement model worked with the existing simulation.

## 7. Limitations and Possible Improvements

Although the implemented environment works, the current vehicle model has several simplifications.

First, it is a kinematic model rather than a complete physical vehicle model. It does not simulate detailed tire forces, lateral slip, or complex vehicle dynamics.

Second, the vehicle cannot move backwards. Negative acceleration only reduces its speed to zero.

Third, the reward function focuses mainly on reaching the destination and avoiding collisions. It does not explicitly penalize sharp steering changes or excessive acceleration.

Possible future improvements include:

- Adding reverse movement.
- Introducing penalties for abrupt steering and acceleration.
- Adding more realistic vehicle dynamics.
- Improving the reward function to encourage smoother driving.
- Testing the environment on different maps and configurations.

These improvements could make the simulation more realistic and provide additional challenges for a reinforcement learning agent.

## 8. Video Demonstration and Reproduction

A video demonstration of the implemented environment is provided here:

**Video:** [Insert video link]

The video demonstrates manual control of the vehicle using acceleration and steering inputs.

To reproduce the environment locally, follow these steps:

1. Clone the repository:

```bash
git clone <repository-link>
```

2. Open the project directory:

```bash
cd ML_Assignment
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Navigate to the source directory:

```bash
cd src
```

5. Run the environment:

```bash
python main.py
```

The Pygame window will open and display the map, the vehicle, the goal, obstacles, and the planned path.

The vehicle can be controlled using W, A, S, D or the arrow keys.

## 9. Conclusion

In this assignment, I implemented a custom robotaxi environment using JAX and extended the original environment with vehicle-based dynamics.

The Kinematic Bicycle Model allows the vehicle to move according to acceleration and steering commands instead of directly changing its position. The observation space was extended with information about the vehicle speed and destination, while the reward function encourages progress towards the goal and penalizes collisions.

The new environment reuses the original map generation, pathfinding, obstacle management, and perception functionality. It was also integrated with the existing Pygame renderer and successfully tested through manual control.

This implementation provides a foundation for applying reinforcement learning algorithms to a more realistic vehicle navigation problem.

---

**Student:** Alisa Safonova  
**Assignment:** IAEML — Assignment 1