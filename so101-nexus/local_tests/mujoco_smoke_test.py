"""Visual MuJoCo test for SO101-Nexus."""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np

import so101_nexus.mujoco  # noqa: F401


def main() -> None:
    print("=" * 60)
    print("SO101-Nexus MuJoCo Visual Test")
    print("=" * 60)

    print("\nCreating environment...")

    env = gym.make(
        "MuJoCoPickLift-v1",
        render_mode="human",
    )

    try:
        print("Environment created successfully.")

        print("\nObservation space:")
        print(env.observation_space)

        print("\nAction space:")
        print(env.action_space)

        print("\nResetting environment...")

        obs, info = env.reset(seed=42)

        print("Environment reset successfully.")
        print("Observation type:", type(obs))

        if isinstance(obs, np.ndarray):
            print("Observation shape:", obs.shape)

        print("\nOpening MuJoCo viewer...")

        # First render creates the passive viewer.
        env.render()

        print("Viewer initialized.")
        print("Starting simulation...")

        for step in range(1500):

            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)

            # Update viewer.
            env.render()

            time.sleep(0.02)

            if step % 100 == 0:
                print(
                    f"Step {step}/1500 | "
                    f"Reward: {reward:.4f}"
                )

            if terminated or truncated:
                obs, info = env.reset()

        print("\nSimulation completed successfully.")

    except KeyboardInterrupt:
        print("\nSimulation stopped.")

    finally:
        print("Closing environment...")
        env.close()

    print("Done.")


if __name__ == "__main__":
    main()