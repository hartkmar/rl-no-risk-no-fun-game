"""Training and evaluation entry point for the Tabular Q-Learning Pig agent."""

from pathlib import Path

from configs.game_config import DEFAULT_GAME_CONFIG
from src.agents.tabular_q import TabularQLearningAgent
from src.envs.pig_env import PigEnv
from src.utils.evaluate import evaluate_policy


def main() -> None:
    """Train the Tabular Q-Learning agent and benchmark against the Hold-at-20 baseline."""
    env = PigEnv(config=DEFAULT_GAME_CONFIG)
    agent = TabularQLearningAgent(
        config=DEFAULT_GAME_CONFIG,
        learning_rate=0.05,
        discount_factor=1.0,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_episodes=150_000,
        seed=DEFAULT_GAME_CONFIG.default_seed,
    )

    print("--- Training Tabular Q-Learning Agent (200,000 episodes) ---")
    agent.train(
        env=env,
        num_episodes=200_000,
        eval_interval=25_000,
        seed=DEFAULT_GAME_CONFIG.default_seed,
    )

    # Final benchmark across 10,000 episodes (identical to baseline protocol)
    final_metrics = evaluate_policy(
        env=env,
        policy_fn=lambda obs: agent.select_action(obs, greedy=True),
        num_episodes=10_000,
        seed=DEFAULT_GAME_CONFIG.default_seed,
    )

    print("\n--- Final Benchmark (10,000 episodes vs. Hold-at-20 Opponent) ---")
    print(
        f"Tabular Q-Learning     | Win Rate: {final_metrics['win_rate']*100:6.2f}% | "
        f"Mean Reward: {final_metrics['mean_reward']:+.4f} | "
        f"Avg Steps: {final_metrics['mean_steps']:.1f}"
    )

    # Persist trained Q-table in runs/ (excluded from Git via .gitignore)
    artifact_path = Path("runs/tabular_q/q_table.npy")
    agent.save(artifact_path)
    print(f"[SAVED] Trained Q-table saved to: {artifact_path}")


if __name__ == "__main__":
    main()