"""Cross-opponent tournament benchmarking all trained agents against Hold-at-20 and Hold-at-25."""

import copy
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Tuple
import numpy as np
from stable_baselines3 import DQN, PPO

from configs.game_config import DEFAULT_GAME_CONFIG, GameConfig
from src.agents.tabular_q import TabularQLearningAgent
from src.envs.pig_env import PigEnv
from src.envs.wrappers import NormalizedObservationWrapper
from src.utils.evaluate import evaluate_policy


def make_config_for_opponent(hold_threshold: int) -> GameConfig:
    """Create a GameConfig copy with the opponent hold threshold set to `hold_threshold`."""
    if is_dataclass(DEFAULT_GAME_CONFIG):
        for f in fields(DEFAULT_GAME_CONFIG):
            if "hold" in f.name or "opponent" in f.name:
                return replace(DEFAULT_GAME_CONFIG, **{f.name: hold_threshold})

    cfg = copy.copy(DEFAULT_GAME_CONFIG)
    for attr in dir(cfg):
        if "hold" in attr or "opponent" in attr:
            setattr(cfg, attr, hold_threshold)
            return cfg
    raise AttributeError("Could not locate opponent hold threshold field on GameConfig.")


def hold_at_20_policy(obs: np.ndarray) -> int:
    """Classical static Hold-at-20 baseline policy."""
    agent_score, _, turn_score = int(obs[0]), int(obs[1]), int(obs[2])
    if agent_score + turn_score >= DEFAULT_GAME_CONFIG.target_score:
        return 0
    return 0 if turn_score >= 20 else 1


def main() -> None:
    """Evaluate all agents across 10,000 episodes against Hold-at-20 and Hold-at-25."""
    tabular_path = Path("runs/tabular_q/q_table.npy")
    dqn_path = Path("runs/dqn/dqn_pig_model.zip")
    ppo_path = Path("runs/ppo/ppo_pig_model.zip")

    for path in (tabular_path, dqn_path, ppo_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing trained artifact: {path}")

    tabular_agent = TabularQLearningAgent.load(tabular_path, config=DEFAULT_GAME_CONFIG)
    dqn_model = DQN.load(dqn_path, device="cpu")
    ppo_model = PPO.load(ppo_path, device="cpu")

    def dqn_policy(obs: np.ndarray) -> int:
        action, _ = dqn_model.predict(obs, deterministic=True)
        return int(action)

    def ppo_policy(obs: np.ndarray) -> int:
        action, _ = ppo_model.predict(obs, deterministic=True)
        return int(action)

    # Tuple format: (Display Name, policy_fn, requires_normalized_obs)
    contenders: List[Tuple[str, Callable[[np.ndarray], int], bool]] = [
        ("Hold-at-20 Heuristic", hold_at_20_policy, False),
        ("Afterstate Tabular Q", lambda o: tabular_agent.select_action(o, greedy=True), False),
        ("DQN (MLP [128, 128])", dqn_policy, True),
        ("PPO (MLP [128, 128])", ppo_policy, True),
    ]

    opponents = [20, 25]
    results: Dict[int, Dict[str, Dict[str, float]]] = {opp: {} for opp in opponents}

    for opp_threshold in opponents:
        cfg = make_config_for_opponent(opp_threshold)
        print(f"\n--- Benchmarking vs. Hold-at-{opp_threshold} Opponent (10,000 episodes) ---")

        for name, policy_fn, normalize in contenders:
            base_env = PigEnv(config=cfg)
            env = (
                NormalizedObservationWrapper(base_env, max_score=float(cfg.target_score))
                if normalize
                else base_env
            )
            metrics = evaluate_policy(
                env=env,
                policy_fn=policy_fn,
                num_episodes=10_000,
                seed=cfg.default_seed,
            )
            results[opp_threshold][name] = metrics
            print(
                f"{name:<24} | Win Rate: {metrics['win_rate']*100:6.2f}% | "
                f"Mean Reward: {metrics['mean_reward']:+.4f} | "
                f"Avg Steps: {metrics['mean_steps']:.1f}"
            )

    print("\n=== Summary Win-Rate Comparison (10,000 Episodes Each) ===")
    print(f"{'Agent / Strategy':<24} | {'vs. Hold-at-20':>15} | {'vs. Hold-at-25':>15} | {'Delta':>8}")
    print("-" * 71)
    for name, _, _ in contenders:
        wr_20 = results[20][name]["win_rate"] * 100.0
        wr_25 = results[25][name]["win_rate"] * 100.0
        delta = wr_25 - wr_20
        print(f"{name:<24} | {wr_20:14.2f}% | {wr_25:14.2f}% | {delta:+7.2f}%")


if __name__ == "__main__":
    main()