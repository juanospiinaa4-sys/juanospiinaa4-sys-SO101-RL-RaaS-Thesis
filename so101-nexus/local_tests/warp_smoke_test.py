import gymnasium as gym
import torch
import so101_nexus.warp


def main():
    print("=" * 60)
    print("SO101-NEXUS WARP GPU SMOKE TEST")
    print("=" * 60)

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is not available.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM: {total_vram:.2f} GB")

    print("\nCreating 32 parallel SO101 Warp environments...")

    envs = gym.make_vec(
        "WarpTouch-v1",
        num_envs=32,
        device="cuda",
        vectorization_mode="vector_entry_point",
    )

    print("Environment creation: SUCCESS")

    print("\nResetting environments...")

    obs, info = envs.reset(seed=0)

    print("Environment reset: SUCCESS")
    print("Observation type:", type(obs))
    print("Observation shape:", getattr(obs, "shape", None))

    if isinstance(obs, torch.Tensor):
        print("Observation device:", obs.device)

    print("\nRunning 100 GPU simulation steps...")

    for step in range(100):
        actions = envs.action_space.sample()

        obs, rewards, terminated, truncated, info = envs.step(actions)

        if step % 10 == 0:
            print(
                f"Step {step:3d}/100 | "
                f"Reward mean: {rewards.float().mean().item():.4f}"
            )

    print("\n100 simulation steps completed successfully.")

    if isinstance(obs, torch.Tensor):
        print("Final observation device:", obs.device)

    if isinstance(rewards, torch.Tensor):
        print("Reward device:", rewards.device)

    envs.close()

    print("\n" + "=" * 60)
    print("SUCCESS")
    print("SO101-Nexus Warp environment is running on the GPU.")
    print("=" * 60)


if __name__ == "__main__":
    main()