"""Gymnasium environment wrappers for Deep Reinforcement Learning agents."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class NormalizedObservationWrapper(gym.ObservationWrapper):
    """Scale discrete [0, target_score] Pig observations into continuous [0.0, 1.0] floats.

    Neural networks (DQN, PPO) converge faster and more reliably when input features
    are normalized to the [0, 1] range rather than raw [0, 100] integer scores.
    """

    def __init__(self, env: gym.Env, max_score: float = 100.0) -> None:
        super().__init__(env)
        self.max_score = float(max_score)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """Normalize raw integer state [agent, opponent, turn] to float32 in [0.0, 1.0]."""
        return obs.astype(np.float32) / self.max_score