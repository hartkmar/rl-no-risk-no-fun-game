"""Evaluation utilities and heuristic baselines for the Pig dice game."""

from typing import Callable, Dict
import numpy as np

from src.envs.pig_env import PigEnv


PolicyFn = Callable[[np.ndarray], int]


def random_policy(obs: np.ndarray) -> int:
    """Select Hold (0) or Roll (1) uniformly at random."""
    return int(np.random.randint(0, 2))


def make_hold_at_n_policy(threshold: int = 20, target_score: int = 100) -> PolicyFn:
    """Create a classic 'Hold-at-N' heuristic policy.

    Rolls until the unbanked turn score reaches `threshold` or banking immediately wins.
    """

    def policy(obs: np.ndarray) -> int:
        agent_score, _, turn_score = obs
        if agent_score + turn_score >= target_score or turn_score >= threshold:
            return 0  # Hold
        return 1  # Roll

    return policy


def evaluate_policy(
    env: PigEnv,
    policy_fn: PolicyFn,
    num_episodes: int = 10_000,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate a deterministic or stochastic policy over `num_episodes` games.

    Returns:
        Dictionary containing win_rate, mean_reward, and mean_episode_length.
    """
    wins = 0
    total_reward = 0.0
    total_steps = 0

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        terminated = False
        truncated = False
        ep_steps = 0

        while not (terminated or truncated):
            action = policy_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_steps += 1

        if reward > 0:
            wins += 1
        total_reward += float(reward)
        total_steps += ep_steps

    return {
        "win_rate": wins / num_episodes,
        "mean_reward": total_reward / num_episodes,
        "mean_steps": total_steps / num_episodes,
    }


def main() -> None:
    """Run baseline benchmarks (Random vs. Hold-at-20) against the Hold-at-20 opponent."""
    env = PigEnv()
    n_games = 10_000

    baselines: Dict[str, PolicyFn] = {
        "Random Policy": random_policy,
        "Hold-at-20 Heuristic": make_hold_at_n_policy(threshold=20),
    }

    print(f"--- Baseline Evaluation ({n_games:,} episodes vs. Hold-at-20 Opponent) ---")
    for name, policy in baselines.items():
        metrics = evaluate_policy(env, policy, num_episodes=n_games, seed=42)
        print(
            f"{name:<22} | Win Rate: {metrics['win_rate']*100:6.2f}% | "
            f"Mean Reward: {metrics['mean_reward']:+.4f} | "
            f"Avg Steps: {metrics['mean_steps']:.1f}"
        )


if __name__ == "__main__":
    main()