"""Verification script for the custom PigEnv Gymnasium environment."""

from gymnasium.utils.env_checker import check_env
from src.envs.pig_env import PigEnv


def main() -> None:
    """Run Gymnasium's official env_checker and simulate one sample episode."""
    env = PigEnv()

    # 1. Official Farama Gymnasium compliance check
    check_env(env, skip_render_check=True)
    print("[SUCCESS] Gymnasium check_env() passed without errors or warnings!")

    # 2. Smoke test: Simulate one episode with a random policy
    obs, info = env.reset(seed=42)
    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1

    print(
        f"[SUCCESS] Sample episode finished in {steps} steps | "
        f"Final State (Agent, Opponent, Turn): {obs.tolist()} | Reward: {reward}"
    )


if __name__ == "__main__":
    main()