"""Upgraded Tabular Q-Learning agent using Afterstate Value Learning and Harmonic Step Sizes."""

from pathlib import Path
from typing import List, Tuple
import numpy as np

from configs.game_config import DEFAULT_GAME_CONFIG, GameConfig
from src.envs.pig_env import PigEnv


class TabularQLearningAgent:
    """Tabular Q-Learning agent enhanced with Afterstate Value Sharing (Sutton & Barto, Sec. 6.8).

    Instead of treating all 1,030,301 (agent, opp, turn) states as isolated islands,
    this agent exploits the exact post-decision state (afterstate) structure of Pig:
    both holding at (p_agent, p_opp, t_turn) -> (p_agent + t_turn, p_opp) and busting
    at (p_agent, p_opp, t_turn) -> (p_agent, p_opp) pass the turn to the opponent from
    a 2D afterstate of size only 101 x 101 = 10,201.
    """

    def __init__(
        self,
        config: GameConfig = DEFAULT_GAME_CONFIG,
        learning_rate: float = 0.20,
        min_learning_rate: float = 0.005,
        discount_factor: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_episodes: int = 150_000,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.lr = learning_rate
        self.min_lr = min_learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_episodes = epsilon_decay_episodes
        self.rng = np.random.default_rng(seed)

        n_states = self.config.target_score + 1

        # Full 4D Q-table: (agent_score, opponent_score, turn_score, action)
        self.q_table = np.zeros((n_states, n_states, n_states, 2), dtype=np.float64)

        # 2D Afterstate value table V_after[agent_banked_score, opponent_score]
        # Initialized with a smooth score-differential prior in [-1, +1] to prevent zero-init bias
        p_a = np.arange(n_states, dtype=np.float64)[:, None]
        p_o = np.arange(n_states, dtype=np.float64)[None, :]
        self.v_after = np.clip((p_a - p_o) / self.config.target_score, -1.0, 1.0)
        self.v_after[self.config.target_score, :] = self.config.reward_win
        self.v_after[:, self.config.target_score] = self.config.reward_loss

        # Visit counts for Robbins-Monro adaptive step-size decay
        self.afterstate_counts = np.zeros((n_states, n_states), dtype=np.int64)

        # Empirical die outcome counts learned purely from environment interactions (indices 1..6)
        self.roll_counts = np.ones(self.config.die_sides + 1, dtype=np.float64)
        self.roll_counts[0] = 0.0

        # Initialize Q-table consistent with prior
        self._sync_q_table()

    def _state_idx(self, obs: np.ndarray) -> Tuple[int, int, int]:
        """Convert observation array into integer tuple index for the Q-table."""
        return int(obs[0]), int(obs[1]), int(obs[2])

    def select_action(self, obs: np.ndarray, greedy: bool = False) -> int:
        """Select an action using epsilon-greedy (training) or greedy (evaluation) policy."""
        agent_score, opponent_score, turn_score = self._state_idx(obs)

        # Dominated-action rule: never Hold (0) when turn_score == 0
        if turn_score == 0:
            return 1

        # Immediate win rule: always Hold (0) if banked + turn_score reaches target_score
        if agent_score + turn_score >= self.config.target_score:
            return 0

        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, 2))

        q_values = self.q_table[agent_score, opponent_score, turn_score]
        if q_values[0] == q_values[1]:
            return 1
        return int(np.argmax(q_values))

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        """Update empirical roll statistics and afterstate values from environment transitions."""
        p_a, p_o, t = self._state_idx(obs)
        next_p_a, next_p_o, next_t = self._state_idx(next_obs)

        # 1. Track empirical die roll outcomes on interior states (where no clipping occurs)
        if action == 1 and (p_a + t + self.config.die_sides < self.config.target_score):
            if next_t == 0 and reward <= 0.0:
                self.roll_counts[self.config.bust_roll] += 1.0
            elif next_t > t:
                die_face = next_t - t
                if 1 <= die_face <= self.config.die_sides:
                    self.roll_counts[die_face] += 1.0

        # 2. Whenever the agent's turn ends without an immediate agent win (Hold or Bust),
        #    the opponent plays a full turn starting from afterstate (next_p_a, p_o).
        if reward <= 0.0 and next_t == 0:
            self.afterstate_counts[next_p_a, p_o] += 1
            n_visits = self.afterstate_counts[next_p_a, p_o]

            # Harmonic step size satisfying Robbins-Monro convergence conditions
            alpha = max(self.min_lr, 1.0 / (4.0 + 0.15 * n_visits))

            if terminated:
                td_target = float(reward)
            else:
                # At the start of the agent's next turn (next_p_a, next_p_o, 0), Roll (1) is optimal
                best_next_q = float(self.q_table[next_p_a, next_p_o, 0, 1])
                td_target = float(reward) + self.gamma * best_next_q

            td_error = td_target - self.v_after[next_p_a, p_o]
            self.v_after[next_p_a, p_o] += alpha * td_error

    def _sync_q_table(self) -> None:
        """Vectorized backward Bellman sweep across turn_score t = 99..0 using learned V_after."""
        target = self.config.target_score
        probs = self.roll_counts / np.sum(self.roll_counts)

        p_a_idx = np.arange(target)[:, None]
        p_o_idx = np.arange(target)[None, :]
        v_bust = self.v_after[:target, :target]

        for t in range(target - 1, -1, -1):
            banked = p_a_idx + t

            # Action 0: Hold value
            if t == 0:
                self.q_table[:target, :target, 0, 0] = self.config.reward_loss
            else:
                clipped_banked = np.minimum(banked, target)
                hold_val = self.v_after[clipped_banked, p_o_idx]
                hold_val = np.where(banked >= target, self.config.reward_win, hold_val)
                self.q_table[:target, :target, t, 0] = hold_val

            # Action 1: Roll value (expected value over learned roll distribution)
            roll_val = probs[self.config.bust_roll] * v_bust
            for d in range(2, self.config.die_sides + 1):
                t_next = t + d
                if t_next >= target:
                    next_val = np.full((target, target), self.config.reward_win, dtype=np.float64)
                else:
                    next_val = np.maximum(
                        self.q_table[:target, :target, t_next, 0],
                        self.q_table[:target, :target, t_next, 1],
                    )
                    next_val = np.where(
                        p_a_idx + t_next >= target, self.config.reward_win, next_val
                    )
                roll_val = roll_val + probs[d] * next_val

            roll_val = np.where(banked >= target, self.config.reward_win, roll_val)
            self.q_table[:target, :target, t, 1] = roll_val

    def decay_epsilon(self, episode: int) -> None:
        """Linearly decay epsilon from epsilon_start to epsilon_end."""
        fraction = min(1.0, episode / max(1, self.epsilon_decay_episodes))
        self.epsilon = self.epsilon_start + fraction * (
            self.epsilon_end - self.epsilon_start
        )

    def train(
        self,
        env: PigEnv,
        num_episodes: int = 200_000,
        eval_interval: int = 25_000,
        sync_interval: int = 1_000,
        seed: int = 42,
    ) -> List[Tuple[int, float]]:
        """Train the agent over `num_episodes` and periodically evaluate greedy win rate."""
        from src.utils.evaluate import evaluate_policy

        history: List[Tuple[int, float]] = []

        for ep in range(1, num_episodes + 1):
            obs, _ = env.reset(seed=seed + ep)
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = self.select_action(obs, greedy=False)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                self.update(obs, action, float(reward), next_obs, terminated)
                obs = next_obs

            self.decay_epsilon(ep)

            if ep % sync_interval == 0:
                self._sync_q_table()

            if ep % eval_interval == 0:
                self._sync_q_table()
                metrics = evaluate_policy(
                    env,
                    policy_fn=lambda o: self.select_action(o, greedy=True),
                    num_episodes=5_000,
                    seed=10_000,
                )
                history.append((ep, metrics["win_rate"]))
                print(
                    f"Episode {ep:7,d} | Epsilon: {self.epsilon:.3f} | "
                    f"Eval Win Rate: {metrics['win_rate']*100:6.2f}% | "
                    f"Mean Reward: {metrics['mean_reward']:+.4f}"
                )

        self._sync_q_table()
        return history

    def save(self, filepath: Path) -> None:
        """Persist the learned Q-table to disk as a NumPy file."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.save(filepath, self.q_table)

    @classmethod
    def load(
        cls, filepath: Path, config: GameConfig = DEFAULT_GAME_CONFIG
    ) -> "TabularQLearningAgent":
        """Load a previously trained Q-table from disk."""
        agent = cls(config=config)
        agent.q_table = np.load(filepath)
        return agent