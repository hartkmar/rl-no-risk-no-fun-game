"""Training and evaluation script for the Deep Q-Network (DQN) Pig agent."""

from pathlib import Path
import numpy as np
from stable_baselines3 import DQN

from configs.game_config import DEFAULT_GAME_CONFIG
from src.envs.pig_env import PigEnv
from src.envs.wrappers import NormalizedObservationWrapper
from src.utils.evaluate import evaluate_policy


def make_env() -> NormalizedObservationWrapper:
    """Create a normalized PigEnv instance compatible with neural network policies."""
    base_env = PigEnv(config=DEFAULT_GAME_CONFIG)
    return NormalizedObservationWrapper(
        base_env, max_score=float(DEFAULT_GAME_CONFIG.target_score)
    )


def main() -> None:
    """Train a DQN agent on PigEnv and benchmark it against established baselines."""
    train_env = make_env()
    eval_env = make_env()

    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=5_000,
        batch_size=256,
        gamma=1.0,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=2_000,
        exploration_fraction=0.5,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.02,
        policy_kwargs={"net_arch": [128, 128]},
        seed=DEFAULT_GAME_CONFIG.default_seed,
        verbose=1,
    )

    total_timesteps = 600_000
    print(f"--- Training DQN Agent ({total_timesteps:,} timesteps) ---")
    model.learn(total_timesteps=total_timesteps, log_interval=1_500)

    def dqn_policy(obs: np.ndarray) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    # Final benchmark across 10,000 episodes (identical protocol to Stage 4)
    final_metrics = evaluate_policy(
        env=eval_env,
        policy_fn=dqn_policy,
        num_episodes=10_000,
        seed=DEFAULT_GAME_CONFIG.default_seed,
    )

    print("\n--- Final Benchmark (10,000 episodes vs. Hold-at-20 Opponent) ---")
    print(
        f"DQN (MLP [128, 128])   | Win Rate: {final_metrics['win_rate']*100:6.2f}% | "
        f"Mean Reward: {final_metrics['mean_reward']:+.4f} | "
        f"Avg Steps: {final_metrics['mean_steps']:.1f}"
    )

    # Persist trained model weights to runs/ (excluded from Git via .gitignore)
    artifact_path = Path("runs/dqn/dqn_pig_model")
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(artifact_path)
    print(f"[SAVED] Trained DQN model saved to: {artifact_path}.zip")


if __name__ == "__main__":
    main()