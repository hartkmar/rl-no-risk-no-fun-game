"""Custom Farama Gymnasium environment for the two-player Pig dice game."""

from typing import Any, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from configs.game_config import DEFAULT_GAME_CONFIG, GameConfig


class PigEnv(gym.Env):
    """Gymnasium environment modeling the two-player Pig dice game as a single-agent MDP.

    Observation Space:
        Box(3,) of dtype int32 representing:
        [agent_banked_score, opponent_banked_score, current_turn_score]

    Action Space:
        Discrete(2):
        0 -> Hold (bank current turn score and pass turn to opponent)
        1 -> Roll (roll the die to accumulate turn points or bust on 1)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config: GameConfig = DEFAULT_GAME_CONFIG,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.render_mode = render_mode

        # Action space: 0 = Hold, 1 = Roll
        self.action_space = spaces.Discrete(2)

        # Observation space: [agent_score, opponent_score, turn_score]
        self.observation_space = spaces.Box(
            low=0,
            high=self.config.target_score,
            shape=(3,),
            dtype=np.int32,
        )

        # Internal state variables
        self.agent_score: int = 0
        self.opponent_score: int = 0
        self.turn_score: int = 0

    def _get_obs(self) -> np.ndarray:
        """Return the current state clipped to valid observation bounds."""
        raw_obs = np.array(
            [self.agent_score, self.opponent_score, self.turn_score],
            dtype=np.int32,
        )
        return np.clip(raw_obs, 0, self.config.target_score)

    def _get_info(self) -> dict[str, Any]:
        """Return diagnostic metadata for logging and debugging."""
        return {
            "agent_score": self.agent_score,
            "opponent_score": self.opponent_score,
            "turn_score": self.turn_score,
        }

    def _roll_die(self) -> int:
        """Roll a fair die using Gymnasium's seeded RNG."""
        return int(self.np_random.integers(1, self.config.die_sides + 1))

    def _play_opponent_turn(self) -> bool:
        """Execute the baseline 'Hold-at-N' opponent policy until hold, bust, or win.

        Returns:
            True if the opponent reached target_score and won the game, False otherwise.
        """
        opp_turn_score = 0
        while True:
            # Stop rolling if opponent already has enough points to win or reached hold threshold
            if (
                self.opponent_score + opp_turn_score >= self.config.target_score
                or opp_turn_score >= self.config.opponent_hold_threshold
            ):
                self.opponent_score += opp_turn_score
                return self.opponent_score >= self.config.target_score

            roll = self._roll_die()
            if roll == self.config.bust_roll:
                # Opponent busted; turn ends with 0 gained points
                return False
            opp_turn_score += roll

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, dict[str, Any]]:
        """Reset the game to the initial state (0, 0, 0)."""
        super().reset(seed=seed)
        self.agent_score = 0
        self.opponent_score = 0
        self.turn_score = 0

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), self._get_info()

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one agent decision step and, if turn ends, simulate the opponent's turn."""
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}. Expected 0 (Hold) or 1 (Roll).")

        terminated = False
        truncated = False
        reward = self.config.reward_step

        if action == 0:  # HOLD
            self.agent_score += self.turn_score
            self.turn_score = 0

            if self.agent_score >= self.config.target_score:
                terminated = True
                reward = self.config.reward_win
            else:
                opponent_won = self._play_opponent_turn()
                if opponent_won:
                    terminated = True
                    reward = self.config.reward_loss

        elif action == 1:  # ROLL
            roll = self._roll_die()
            if roll == self.config.bust_roll:
                # Agent busted: lose turn points and pass turn to opponent
                self.turn_score = 0
                opponent_won = self._play_opponent_turn()
                if opponent_won:
                    terminated = True
                    reward = self.config.reward_loss
            else:
                self.turn_score += roll
                # Optional immediate win check if banked + unbanked reaches target_score
                if self.agent_score + self.turn_score >= self.config.target_score:
                    self.agent_score += self.turn_score
                    self.turn_score = 0
                    terminated = True
                    reward = self.config.reward_win

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self) -> None:
        """Print a human-readable snapshot of the current game state."""
        print(
            f"Agent: {self.agent_score:3d} | "
            f"Opponent: {self.opponent_score:3d} | "
            f"Current Turn: {self.turn_score:3d}"
        )