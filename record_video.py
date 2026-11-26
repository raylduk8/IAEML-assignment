"""Render a deterministic evaluation episode to a video file.

Run from the repository root:

    PYTHONPATH=src python record_video.py \
        --checkpoint artifacts/robotaxi_ppo.msgpack \
        --output reports/robotaxi_demo.webm

The script uses Pygame's dummy video driver, so it works on a headless
machine.  Frames are encoded with GStreamer (VP8/WebM).
"""

import argparse
import os
import shutil
import subprocess

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import jax
import jax.numpy as jnp
import pygame
from flax import serialization

from algorithms.ppo import ActorCritic
from env.robotaxi import RobotaxiEnv
from utils.autoreset import AutoResetWrapper
from utils.renderer import PygameFrontend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="artifacts/robotaxi_ppo.msgpack",
    )
    parser.add_argument(
        "--output",
        default="reports/robotaxi_demo.webm",
    )
    parser.add_argument("--capture-every", type=int, default=6)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--cell-size", type=int, default=32)
    args = parser.parse_args()

    frames_dir = "artifacts/video_frames"
    if os.path.isdir(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    max_steps = 2500

    key = jax.random.PRNGKey(7)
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

    action_scale = jnp.array(
        [env_params.max_acceleration, env_params.max_steering_angle],
        dtype=jnp.float32,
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

    env = AutoResetWrapper(RobotaxiEnv, env_params, init_state)
    frontend = PygameFrontend(
        env, env_params, init_state, eval_mode=True
    )
    # Smaller resolution keeps the video file small.
    frontend.CELL_SIZE = args.cell_size
    height, width = env_params.map_height_width
    frontend.screen = pygame.display.set_mode(
        (int(width) * args.cell_size, int(height) * args.cell_size)
    )
    frontend.COLLIDER_RADIUS_PX = args.cell_size // 2
    frontend.AGENT_RADIUS_PX = args.cell_size // 2
    frontend.GOAL_RADIUS_PX = args.cell_size // 2
    frontend.OBSTACLE_SIDE_PX = args.cell_size

    def draw_compact_info(screen, info, **kwargs):
        font = pygame.font.SysFont("DejaVu Sans", 11)
        lines = [
            f"time {int(info['time']) / 60.0:5.1f} s",
            f"speed {float(info['speed']):.2f}",
            f"goal {float(info['distance_to_goal']):.2f}",
            f"path {float(info['distance_to_path']):.2f}",
        ]
        width = 92
        line_height = 14
        pygame.draw.rect(
            screen,
            (255, 255, 255),
            (0, 0, width, line_height * len(lines) + 4),
        )
        for i, line in enumerate(lines):
            text = font.render(line, True, (0, 0, 0))
            screen.blit(text, (4, 3 + i * line_height))

    frontend.draw_info = draw_compact_info

    frontend.obs = observation
    frontend.state = state
    frontend.info = {
        "time": 0,
        "speed": 0.0,
        "distance_to_goal": float(observation.distance_to_goal),
        "distance_to_path": float(observation.distance_to_path),
        "direction_of_path": observation.direction_of_path,
    }

    frame_index = 0

    def save_frame():
        nonlocal frame_index
        frontend.draw()
        pygame.image.save(
            frontend.screen,
            os.path.join(frames_dir, f"frame_{frame_index:05d}.png"),
        )
        frame_index += 1

    save_frame()

    step = 0
    for step in range(max_steps):
        mean, _, _ = model.apply(
            model_params, frontend.obs.as_vector()
        )
        action = jnp.tanh(mean) * action_scale

        key, step_key = jax.random.split(key)
        observation, state, reward, done, info = RobotaxiEnv.step(
            step_key, frontend.state, action, env_params
        )

        frontend.obs = observation
        frontend.state = state
        frontend.info = info

        if (step + 1) % args.capture_every == 0:
            save_frame()
        if bool(done):
            save_frame()
            break

        if (step + 1) % 300 == 0:
            print(
                f"step {step + 1} | frames {frame_index} | "
                f"goal distance {float(info['distance_to_goal']):.2f}",
                flush=True,
            )

    pygame.quit()

    print(
        f"Episode finished at step {step + 1} | "
        f"goal distance {float(info['distance_to_goal']):.2f} | "
        f"{frame_index} frames"
    )

    pattern = os.path.join(frames_dir, "frame_%05d.png")
    command = [
        "gst-launch-1.0",
        "-e",
        "multifilesrc",
        f"location={pattern}",
        "index=0",
        f"caps=image/png,framerate={args.fps}/1",
        "!",
        "pngdec",
        "!",
        "videoconvert",
        "!",
        "vp8enc",
        "deadline=1",
        "cpu-used=4",
        "!",
        "webmmux",
        "!",
        "filesink",
        f"location={args.output}",
    ]

    try:
        subprocess.run(command, check=True)
        print(f"Video written to {args.output}")
        shutil.rmtree(frames_dir)
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        print(
            f"Could not encode video ({error}). "
            f"Frames are kept in {frames_dir}."
        )


if __name__ == "__main__":
    main()
