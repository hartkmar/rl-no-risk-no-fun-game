"""Configuration parameters for the Pig Dice Game environment and baseline policies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GameConfig:
    """Immutable configuration for the Pig dice game MDP environment.

    Attributes:
        target_score: Total banked points required to win the game (standard Pig: 100).
        die_sides: Number of sides on the standard fair die (standard: 6).
        bust_roll: Die outcome that ends the turn and forfeits unbanked points (standard: 1).
        reward_win: Sparse terminal reward granted when the agent reaches target_score.
        reward_loss: Sparse terminal reward granted when the opponent reaches target_score.
        reward_step: Intermediate reward granted on non-terminal transitions.
        opponent_hold_threshold: Turn score threshold for the baseline 'Hold-at-N' opponent.
        default_seed: Default random seed for reproducible experiments.
    """

    target_score: int = 100
    die_sides: int = 6
    bust_roll: int = 1

    # Sparse terminal reward structure
    reward_win: float = 1.0
    reward_loss: float = -1.0
    reward_step: float = 0.0

    # Baseline opponent heuristic ("Hold-at-20")
    opponent_hold_threshold: int = 20

    # Reproducibility
    default_seed: int = 42


# Default configuration instance ready for import across modules
DEFAULT_GAME_CONFIG = GameConfig()