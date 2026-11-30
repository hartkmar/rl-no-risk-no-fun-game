"""Symmetric 1v1 Round-Robin Tournament Engine for Pig Reinforcement Learning Agents.

This module provides a fully modular, publication-grade tournament engine for
evaluating Pig dice game contenders (Tabular Q, DQN, PPO, and heuristic baselines).

Key Features:
    1. Symmetric First-Player Balancing: Exactly half of all matches are played with
       Agent A as Player 1 and the other half with Agent B as Player 1 to eliminate
       the first-player structural advantage.
    2. Policy Precomputation / Caching: Complete vectorization of DQN and PPO policies
       across all (101, 101, 101) discrete states via batch GPU/CPU PyTorch forward
       passes, accelerating tournament execution from ~15 minutes to ~30 seconds.
    3. Bradley-Terry Elo Rating: Deterministic, order-independent rating computation
       with Laplace score smoothing and Newton-Raphson optimization.
    4. Publication-Ready Visualizations: 300 DPI sorted win-rate heatmap with masked
       diagonal and Elo score annotations.
    5. Clean Public API: Directly importable by CLI scripts and interactive Jupyter
       showcase notebooks.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from stable_baselines3 import DQN, PPO

from configs.game_config import DEFAULT_GAME_CONFIG
from src.agents.tabular_q import TabularQLearningAgent
from src.utils.evaluate import random_policy


@dataclass
class Contender:
    """Represents a tournament participant with policy functions and cached lookup tables.

    Attributes:
        name: Human-readable display name for tables and plots.
        policy_fn: Callable taking a raw observation array [my_score, opp_score, turn_score]
            and returning an integer action (0: Hold, 1: Roll). Used for demo matches and fallback.
        action_table: Optional 3D NumPy array of shape (target_score + 1, target_score + 1, target_score + 1)
            containing precomputed greedy actions for instantaneous O(1) state lookup.
        is_random: If True, indicates a stochastic agent requiring runtime random sampling.
        requires_normalized_obs: If True, neural models require input scaled to [0.0, 1.0].
    """

    name: str
    policy_fn: Callable[[np.ndarray], int]
    action_table: Optional[np.ndarray] = None
    is_random: bool = False
    requires_normalized_obs: bool = False


@dataclass
class TournamentResult:
    """Contains complete tournament metrics, win-rate matrices, and computed ratings.

    Attributes:
        contenders: Ordered list of contender names as evaluated in the tournament.
        win_rate_matrix: 2D NumPy array of shape (N, N) where entry [i, j] represents
            the win rate of contender i against contender j across all balanced games.
        elo_ratings: Dictionary mapping each contender name to its calculated Elo rating.
        total_win_rates: Dictionary mapping each contender name to its overall win rate across all opponents.
        episodes_per_pair: Number of simulated games per pair (half as P1, half as P2).
        sorted_indices: Order of contenders sorted descending by Elo rating.
    """

    contenders: List[str]
    win_rate_matrix: np.ndarray
    elo_ratings: Dict[str, float]
    total_win_rates: Dict[str, float]
    episodes_per_pair: int
    sorted_indices: List[int]


def make_heuristic_policy(
    threshold: int,
    target_score: int = 100,
) -> Callable[[np.ndarray], int]:
    """Create a classical Hold-at-N heuristic policy.

    The policy holds if the current turn points reach `threshold` or if banking the
    turn score immediately reaches or exceeds `target_score`. If turn score is 0,
    the agent must roll (dominated-action rule).

    Args:
        threshold: Banked turn score at which the agent chooses to hold.
        target_score: Total points needed to win the game.

    Returns:
        Policy callable taking obs [my_score, opp_score, turn_score] -> action (0: Hold, 1: Roll).
    """

    def policy(obs: np.ndarray) -> int:
        my_score = int(obs[0])
        turn_score = int(obs[2])

        # Dominated-action rule: holding with 0 turn points forfeits the turn with zero gain
        if turn_score == 0:
            return 1  # Roll

        # Immediate winning condition: banking now wins the game
        if my_score + turn_score >= target_score:
            return 0  # Hold

        # Standard threshold heuristic
        return 0 if turn_score >= threshold else 1

    return policy


def load_contenders(
    runs_dir: Path = Path("runs"),
    target_score: int = 100,
    device: str = "cpu",
) -> List[Contender]:
    """Load all trained RL models and heuristic baselines into Contender objects.

    Inspects `runs_dir` for Tabular Q (`q_table.npy`), DQN (`dqn_pig_model.zip`),
    and PPO (`ppo_pig_model.zip`), and configures the standard baselines (Hold-at-20,
    Hold-at-25, and Random).

    Args:
        runs_dir: Root directory where trained model checkpoints are stored.
        target_score: Game winning score (standard: 100).
        device: Device to load PyTorch models on ('cpu' or 'cuda').

    Returns:
        List of initialized Contender instances ready for precomputation and tournament.
    """
    contenders: List[Contender] = []

    # 1. Afterstate Tabular Q-Learning Agent
    tabular_path = runs_dir / "tabular_q" / "q_table.npy"
    if tabular_path.exists():
        tabular_agent = TabularQLearningAgent.load(tabular_path, config=DEFAULT_GAME_CONFIG)

        def tabular_policy(obs: np.ndarray) -> int:
            return tabular_agent.select_action(obs, greedy=True)

        contenders.append(
            Contender(
                name="Afterstate Tabular Q",
                policy_fn=tabular_policy,
                is_random=False,
                requires_normalized_obs=False,
            )
        )
    else:
        print(f"[Warning] Tabular Q artifact not found at {tabular_path}. Skipping.")

    # 2. Deep Q-Network (DQN) Agent
    dqn_path = runs_dir / "dqn" / "dqn_pig_model.zip"
    if dqn_path.exists():
        dqn_model = DQN.load(dqn_path, device=device)

        def dqn_policy(obs: np.ndarray) -> int:
            norm_obs = obs.astype(np.float32) / float(target_score)
            action, _ = dqn_model.predict(norm_obs, deterministic=True)
            return int(action)

        contenders.append(
            Contender(
                name="DQN (MLP [128, 128])",
                policy_fn=dqn_policy,
                is_random=False,
                requires_normalized_obs=True,
            )
        )
    else:
        print(f"[Warning] DQN artifact not found at {dqn_path}. Skipping.")

    # 3. Proximal Policy Optimization (PPO) Agent
    ppo_path = runs_dir / "ppo" / "ppo_pig_model.zip"
    if ppo_path.exists():
        ppo_model = PPO.load(ppo_path, device=device)

        def ppo_policy(obs: np.ndarray) -> int:
            norm_obs = obs.astype(np.float32) / float(target_score)
            action, _ = ppo_model.predict(norm_obs, deterministic=True)
            return int(action)

        contenders.append(
            Contender(
                name="PPO (MLP [128, 128])",
                policy_fn=ppo_policy,
                is_random=False,
                requires_normalized_obs=True,
            )
        )
    else:
        print(f"[Warning] PPO artifact not found at {ppo_path}. Skipping.")

    # 4. Canonical Heuristic Baseline: Hold-at-20
    contenders.append(
        Contender(
            name="Hold-at-20 Heuristic",
            policy_fn=make_heuristic_policy(threshold=20, target_score=target_score),
            is_random=False,
            requires_normalized_obs=False,
        )
    )

    # 5. Out-of-Distribution Heuristic Baseline: Hold-at-25
    contenders.append(
        Contender(
            name="Hold-at-25 Heuristic",
            policy_fn=make_heuristic_policy(threshold=25, target_score=target_score),
            is_random=False,
            requires_normalized_obs=False,
        )
    )

    # 6. Baseline: Random Policy (Uniform 50/50 Roll vs. Hold)
    contenders.append(
        Contender(
            name="Random Policy",
            policy_fn=random_policy,
            is_random=True,
            requires_normalized_obs=False,
        )
    )

    return contenders


def precompute_policy_tables(
    contenders: List[Contender],
    runs_dir: Path = Path("runs"),
    target_score: int = 100,
    device: str = "cpu",
    sanity_check: bool = True,
) -> None:
    """Precompute full 3D discrete action lookup tables for deterministic agents.

    For each deterministic agent, this function computes an `action_table` array of shape
    (101, 101, 101) with dtype int8 where entry [my_score, opp_score, turn_score]
    stores the greedy action (0: Hold, 1: Roll).

    For DQN and PPO, this is executed via a single batched PyTorch forward pass across
    all 1,030,301 states, taking < 1 second per model and replacing millions of
    sequential Python/PyTorch inference calls during tournament simulation.

    Args:
        contenders: List of Contender objects to populate with action tables.
        runs_dir: Directory containing trained PyTorch/NumPy model files.
        target_score: Winning score threshold (standard: 100).
        device: PyTorch device ('cpu' or 'cuda').
        sanity_check: If True, tests 500 random states against SB3 model.predict to assert 100% match.
    """
    n_states = target_score + 1

    # Generate full Cartesian coordinate grid for all discrete states [s_my, s_opp, turn]
    scores = np.arange(n_states, dtype=np.float32)
    grid_my, grid_opp, grid_turn = np.meshgrid(scores, scores, scores, indexing="ij")
    all_raw_states = np.stack(
        [grid_my.ravel(), grid_opp.ravel(), grid_turn.ravel()],
        axis=1,
    )  # Shape: (1,030,301, 3)

    # Normalized float observations for neural networks [0.0, 1.0]
    all_norm_states = all_raw_states / float(target_score)

    # Prepare PyTorch tensor for batched neural network evaluation
    tensor_norm_obs = torch.as_tensor(all_norm_states, dtype=torch.float32, device=device)

    # Pre-identify canonical state constraints:
    # 1. Dominated action: turn_score == 0 must always roll (action 1)
    # 2. Immediate win: my_score + turn_score >= target_score must always hold (action 0)
    is_turn_zero = (grid_turn == 0)
    is_immediate_win = (grid_my + grid_turn >= target_score)

    for contender in contenders:
        if contender.is_random:
            # Random policy must sample dynamically at runtime
            contender.action_table = None
            continue

        start_time = time.time()

        if contender.name == "Afterstate Tabular Q":
            # Tabular Q directly uses its learned Q-table
            tabular_path = runs_dir / "tabular_q" / "q_table.npy"
            q_table = np.load(tabular_path)  # Shape: (101, 101, 101, 2)

            # Argmax over action axis (0: Hold, 1: Roll); break ties with Roll (1)
            q_hold = q_table[:, :, :, 0]
            q_roll = q_table[:, :, :, 1]
            table = np.where(q_hold > q_roll, np.int8(0), np.int8(1))

            # Apply dominated-action and immediate-win rules
            table[is_turn_zero] = 1
            table[is_immediate_win] = 0
            contender.action_table = table

        elif contender.name == "DQN (MLP [128, 128])":
            dqn_path = runs_dir / "dqn" / "dqn_pig_model.zip"
            dqn_model = DQN.load(dqn_path, device=device)

            with torch.no_grad():
                # Forward pass through Q-network
                q_values = dqn_model.policy.q_net(tensor_norm_obs)
                greedy_actions = torch.argmax(q_values, dim=1).cpu().numpy().astype(np.int8)

            table = greedy_actions.reshape(n_states, n_states, n_states)

            # Apply dominated-action and immediate-win rules
            table[is_turn_zero] = 1
            table[is_immediate_win] = 0
            contender.action_table = table

            # Sanity check: verify lookup table against SB3 predict on random states
            if sanity_check:
                rng_test = np.random.default_rng(DEFAULT_GAME_CONFIG.default_seed)
                sample_states = rng_test.integers(0, n_states, size=(500, 3))
                for s in sample_states:
                    s_my, s_opp, s_turn = int(s[0]), int(s[1]), int(s[2])
                    table_act = int(contender.action_table[s_my, s_opp, s_turn])
                    # Compare with rule-aware predict
                    if s_turn == 0:
                        expected_act = 1
                    elif s_my + s_turn >= target_score:
                        expected_act = 0
                    else:
                        norm_s = s.astype(np.float32) / float(target_score)
                        expected_act = int(dqn_model.predict(norm_s, deterministic=True)[0])
                    assert table_act == expected_act, (
                        f"DQN sanity check failed at state ({s_my}, {s_opp}, {s_turn}): "
                        f"table={table_act} vs expected={expected_act}"
                    )

        elif contender.name == "PPO (MLP [128, 128])":
            ppo_path = runs_dir / "ppo" / "ppo_pig_model.zip"
            ppo_model = PPO.load(ppo_path, device=device)

            with torch.no_grad():
                # Forward pass through actor network
                features = ppo_model.policy.extract_features(tensor_norm_obs)
                latent_pi = ppo_model.policy.mlp_extractor.forward_actor(features)
                action_logits = ppo_model.policy.action_net(latent_pi)
                greedy_actions = torch.argmax(action_logits, dim=1).cpu().numpy().astype(np.int8)

            table = greedy_actions.reshape(n_states, n_states, n_states)

            # Apply dominated-action and immediate-win rules
            table[is_turn_zero] = 1
            table[is_immediate_win] = 0
            contender.action_table = table

            # Sanity check: verify lookup table against SB3 predict on random states
            if sanity_check:
                rng_test = np.random.default_rng(DEFAULT_GAME_CONFIG.default_seed)
                sample_states = rng_test.integers(0, n_states, size=(500, 3))
                for s in sample_states:
                    s_my, s_opp, s_turn = int(s[0]), int(s[1]), int(s[2])
                    table_act = int(contender.action_table[s_my, s_opp, s_turn])
                    if s_turn == 0:
                        expected_act = 1
                    elif s_my + s_turn >= target_score:
                        expected_act = 0
                    else:
                        norm_s = s.astype(np.float32) / float(target_score)
                        expected_act = int(ppo_model.predict(norm_s, deterministic=True)[0])
                    assert table_act == expected_act, (
                        f"PPO sanity check failed at state ({s_my}, {s_opp}, {s_turn}): "
                        f"table={table_act} vs expected={expected_act}"
                    )

        elif contender.name == "Hold-at-20 Heuristic":
            table = np.ones((n_states, n_states, n_states), dtype=np.int8)
            table[:, :, 20:] = 0
            table[is_turn_zero] = 1
            table[is_immediate_win] = 0
            contender.action_table = table

        elif contender.name == "Hold-at-25 Heuristic":
            table = np.ones((n_states, n_states, n_states), dtype=np.int8)
            table[:, :, 25:] = 0
            table[is_turn_zero] = 1
            table[is_immediate_win] = 0
            contender.action_table = table

        elapsed = time.time() - start_time
        print(f"  [Precomputed] {contender.name:<24} action table ready in {elapsed:.2f}s")


def play_pig_game(
    p1: Contender,
    p2: Contender,
    rng: np.random.Generator,
    target_score: int = 100,
) -> int:
    """Simulate a single 1v1 game of Pig between Player 1 and Player 2 until a winner emerges.

    Player 1 takes the initial turn. At each decision point, the acting player observes
    [my_score, opp_score, turn_score] from its own perspective.

    Fast path: Uses precomputed 3D action tables for O(1) integer array lookups.
    Fallback / Random: Queries policy_fn directly.

    Args:
        p1: Contender playing as Player 1 (first move).
        p2: Contender playing as Player 2 (second move).
        rng: Seeded NumPy random number generator for fair die rolling.
        target_score: Points required to win the game (standard: 100).

    Returns:
        Integer: 1 if Player 1 won, 2 if Player 2 won.
    """
    s1: int = 0
    s2: int = 0

    p1_table = p1.action_table
    p2_table = p2.action_table
    p1_is_random = p1.is_random
    p2_is_random = p2.is_random

    while True:
        # ---------------------------------------------------------
        # Player 1 Turn
        # ---------------------------------------------------------
        turn_score = 0
        while True:
            # Action selection: 0 = Hold, 1 = Roll
            if turn_score == 0:
                action = 1
            elif s1 + turn_score >= target_score:
                action = 0
            elif p1_table is not None:
                action = int(p1_table[s1, s2, turn_score])
            elif p1_is_random:
                action = int(rng.integers(0, 2))
            else:
                obs = np.array([s1, s2, turn_score], dtype=np.int32)
                action = p1.policy_fn(obs)

            if action == 0:
                # Player 1 holds: bank accumulated turn points and pass turn
                s1 += turn_score
                break

            # Action == 1 (Roll die)
            roll = int(rng.integers(1, 7))
            if roll == 1:
                # Bust roll: forfeit all turn score and pass turn
                turn_score = 0
                break

            turn_score += roll
            # Check for immediate win during rolling
            if s1 + turn_score >= target_score:
                s1 += turn_score
                break

        # Check terminal condition after Player 1's turn
        if s1 >= target_score:
            return 1

        # ---------------------------------------------------------
        # Player 2 Turn (Perspective swapped: s2 is my_score, s1 is opp_score)
        # ---------------------------------------------------------
        turn_score = 0
        while True:
            if turn_score == 0:
                action = 1
            elif s2 + turn_score >= target_score:
                action = 0
            elif p2_table is not None:
                action = int(p2_table[s2, s1, turn_score])
            elif p2_is_random:
                action = int(rng.integers(0, 2))
            else:
                obs = np.array([s2, s1, turn_score], dtype=np.int32)
                action = p2.policy_fn(obs)

            if action == 0:
                s2 += turn_score
                break

            roll = int(rng.integers(1, 7))
            if roll == 1:
                turn_score = 0
                break

            turn_score += roll
            if s2 + turn_score >= target_score:
                s2 += turn_score
                break

        if s2 >= target_score:
            return 2


def play_balanced_match(
    p1: Contender,
    p2: Contender,
    episodes: int = 10_000,
    seed: int = 42,
    target_score: int = 100,
) -> Tuple[float, float]:
    """Execute a symmetric first-player balanced match between two contenders.

    To eliminate the structural advantage of moving first:
    - Half the episodes are played with p1 as Player 1 (first mover) and p2 as Player 2.
    - Half the episodes are played with p2 as Player 1 (first mover) and p1 as Player 2.

    Args:
        p1: First contender.
        p2: Second contender.
        episodes: Total number of games to simulate (must be even; adjusted if odd).
        seed: Random seed for deterministic reproducibility.
        target_score: Winning score threshold.

    Returns:
        Tuple of (win_rate_p1, win_rate_p2) summing to exactly 1.0.
    """
    if episodes % 2 != 0:
        episodes += 1

    half_games = episodes // 2
    rng = np.random.default_rng(seed)

    p1_total_wins = 0

    # Phase 1: p1 moves first, p2 moves second
    for _ in range(half_games):
        winner = play_pig_game(p1, p2, rng, target_score=target_score)
        if winner == 1:
            p1_total_wins += 1

    # Phase 2: p2 moves first, p1 moves second
    for _ in range(half_games):
        winner = play_pig_game(p2, p1, rng, target_score=target_score)
        if winner == 2:  # p1 won as second player
            p1_total_wins += 1

    win_rate_p1 = p1_total_wins / float(episodes)
    win_rate_p2 = 1.0 - win_rate_p1
    return win_rate_p1, win_rate_p2


def compute_elo_ratings(
    win_rate_matrix: np.ndarray,
    contender_names: List[str],
    base_rating: float = 1500.0,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> Dict[str, float]:
    """Calculate Bradley-Terry Elo ratings from a pairwise win-rate matrix.

    This function performs Maximum Likelihood Estimation (MLE) of player skills
    using a regularized Newton-Raphson optimizer. It is strictly order-independent,
    deterministic, and mathematically principled for round-robin tournaments.

    To ensure numerical robustness against extreme 0.0% or 100.0% win rates
    (e.g., in low-sample smoke tests vs. Random Policy), win rates are gently clipped
    and a small L2 Ridge damping term is added to the Hessian denominator.

    Args:
        win_rate_matrix: 2D array of shape (N, N) where matrix[i, j] is the win rate of i vs j.
        contender_names: List of contender names corresponding to rows/columns.
        base_rating: Mean anchor rating across all players (default: 1500.0).
        max_iter: Maximum Newton-Raphson update iterations.
        tol: Convergence tolerance for maximum Elo change per step.

    Returns:
        Dictionary mapping contender name to its calculated Elo rating.
    """
    n = len(contender_names)
    ratings = np.full(n, base_rating, dtype=np.float64)

    # Safety clipping to avoid infinite log-odds when an agent wins/loses 100% of games
    eps = 1e-4
    w_safe = np.clip(win_rate_matrix, eps, 1.0 - eps)

    # Total empirical score S_i across all opponents j != i
    np.fill_diagonal(w_safe, 0.0)
    actual_scores = np.sum(w_safe, axis=1)

    for _ in range(max_iter):
        # Difference matrix: (R_j - R_i) / 400
        diff = (ratings[None, :] - ratings[:, None]) / 400.0

        # Logistic expected score: E_ij = 1 / (1 + 10^((R_j - R_i)/400))
        expected = 1.0 / (1.0 + 10.0 ** diff)
        np.fill_diagonal(expected, 0.0)
        expected_scores = np.sum(expected, axis=1)

        # Gradient: actual - expected
        grad = actual_scores - expected_scores

        # Hessian diagonal (second derivative with Ridge regularization to prevent division by zero)
        hessian = (np.log(10.0) / 400.0) * np.sum(expected * (1.0 - expected), axis=1) + 1e-3

        delta = grad / hessian
        ratings += delta

        # Re-center mean rating to base_rating
        ratings -= np.mean(ratings) - base_rating

        if np.max(np.abs(delta)) < tol:
            break

    return {name: float(round(r, 1)) for name, r in zip(contender_names, ratings)}


def run_tournament(
    contenders: Optional[List[Contender]] = None,
    episodes_per_pair: int = 10_000,
    seed: int = 42,
    target_score: int = 100,
    verbose: bool = True,
) -> TournamentResult:
    """Execute the full 1v1 Round-Robin Tournament across all contender pairings.

    Args:
        contenders: Optional pre-loaded list of Contenders. If None, loaded via `load_contenders`.
        episodes_per_pair: Total games per pair (half as P1, half as P2; default 10,000).
        seed: Random seed for tournament reproducibility.
        target_score: Winning score (standard: 100).
        verbose: If True, prints progress and formatted leaderboard to console.

    Returns:
        TournamentResult containing matrices, Elo ratings, and sorted indices.
    """
    if contenders is None:
        contenders = load_contenders(target_score=target_score)

    # Precompute action tables if not already present
    needs_precomputation = any(c.action_table is None for c in contenders if not c.is_random)
    if needs_precomputation:
        if verbose:
            print("--- Precomputing Policy Action Tables (Discrete 101x101x101) ---")
        precompute_policy_tables(contenders, target_score=target_score)

    n = len(contenders)
    names = [c.name for c in contenders]
    matrix = np.full((n, n), 0.5, dtype=np.float64)

    total_pairs = (n * (n - 1)) // 2
    pair_count = 0

    if verbose:
        print(f"\n--- Starting 1v1 Round-Robin Tournament ({episodes_per_pair:,} games/pair) ---")
        print(f"Total contenders: {n} | Total pairings: {total_pairs} | Balanced seeds: {seed}")

    start_tournament_time = time.time()

    # Evaluate each unordered pair (i, j) with i < j
    for i in range(n):
        for j in range(i + 1, n):
            pair_count += 1
            p1 = contenders[i]
            p2 = contenders[j]

            # Use distinct deterministic seed per pairing derived from base seed
            pair_seed = seed + (i * 1000) + j
            wr_p1, wr_p2 = play_balanced_match(
                p1=p1,
                p2=p2,
                episodes=episodes_per_pair,
                seed=pair_seed,
                target_score=target_score,
            )

            matrix[i, j] = wr_p1
            matrix[j, i] = wr_p2

            if verbose:
                print(
                    f"  [{pair_count:2d}/{total_pairs}] {p1.name:<22} vs. {p2.name:<22}: "
                    f"{wr_p1*100:5.1f}% - {wr_p2*100:5.1f}%"
                )

    tournament_duration = time.time() - start_tournament_time

    # Calculate overall win rates (average against all other opponents)
    total_win_rates: Dict[str, float] = {}
    for i, name in enumerate(names):
        other_indices = [idx for idx in range(n) if idx != i]
        total_win_rates[name] = float(np.mean(matrix[i, other_indices]))

    # Compute Bradley-Terry Elo ratings
    elo_ratings = compute_elo_ratings(matrix, names)

    # Sort contenders descending by Elo rating
    sorted_indices = sorted(range(n), key=lambda idx: elo_ratings[names[idx]], reverse=True)

    result = TournamentResult(
        contenders=names,
        win_rate_matrix=matrix,
        elo_ratings=elo_ratings,
        total_win_rates=total_win_rates,
        episodes_per_pair=episodes_per_pair,
        sorted_indices=sorted_indices,
    )

    if verbose:
        print(f"\nTournament completed in {tournament_duration:.2f} seconds.")
        print("\n" + "=" * 78)
        print(f"{'Rank':<5} | {'Agent / Contender':<24} | {'Elo Rating':>10} | {'Overall Win Rate':>18}")
        print("=" * 78)
        for rank, idx in enumerate(sorted_indices, start=1):
            c_name = names[idx]
            elo = elo_ratings[c_name]
            owr = total_win_rates[c_name] * 100.0
            print(f"{rank:<5} | {c_name:<24} | {elo:>10.1f} | {owr:>17.2f}%")
        print("=" * 78)

    return result


def plot_tournament_heatmap(
    result: TournamentResult,
    output_path: Optional[Path] = Path("reports/figures/round_robin_heatmap.png"),
    dpi: int = 300,
) -> plt.Figure:
    """Generate and save a publication-quality 300 DPI pairwise win-rate matrix heatmap.

    Contenders are sorted along both axes descending by their computed Elo rating.
    The self-play diagonal is cleanly masked.

    Args:
        result: TournamentResult returned by `run_tournament`.
        output_path: Optional path to save PNG figure. If None, figure is not written to disk.
        dpi: Resolution for saved raster image (default: 300).

    Returns:
        Matplotlib Figure object for interactive display or notebook rendering.
    """
    sorted_indices = result.sorted_indices
    sorted_names = [result.contenders[i] for i in sorted_indices]
    sorted_labels = [f"{name}\n({result.elo_ratings[name]:.0f})" for name in sorted_names]

    # Reorder matrix rows and columns according to Elo rank
    sorted_matrix = result.win_rate_matrix[np.ix_(sorted_indices, sorted_indices)] * 100.0

    # Mask diagonal (self-play has no meaningful win rate)
    mask = np.eye(len(sorted_names), dtype=bool)

    # Style configuration
    sns.set_theme(style="white", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(10, 8.5))

    # Heatmap with diverging colormap centered at 50% win rate
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(
        sorted_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=50.0,
        vmin=0.0,
        vmax=100.0,
        cbar_kws={"label": "Win Rate (% vs. Column Opponent)", "shrink": 0.8},
        linewidths=1.0,
        linecolor="white",
        square=True,
        ax=ax,
    )

    ax.set_title(
        f"Pig RL 1v1 Round-Robin Tournament ({result.episodes_per_pair:,} Games/Pair)\n"
        "Symmetric First-Player Balanced Win-Rate Matrix & Elo Rankings",
        fontsize=13,
        fontweight="bold",
        pad=16,
    )
    ax.set_xlabel("Opponent (Column)", fontsize=11, fontweight="semibold", labelpad=10)
    ax.set_ylabel("Agent (Row)", fontsize=11, fontweight="semibold", labelpad=10)

    ax.set_xticklabels(sorted_labels, rotation=45, ha="right", fontsize=9.5)
    ax.set_yticklabels(sorted_labels, rotation=0, fontsize=9.5)

    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"[Figure Saved] Publication heatmap written to {output_path} ({dpi} DPI)")

    return fig


def play_demo_match(
    p1: Contender,
    p2: Contender,
    seed: int = 42,
    target_score: int = 100,
    verbose: bool = True,
) -> str:
    """Simulate an annotated showcase 1v1 Pig match with turn-by-turn commentary.

    Provides a move-by-move explanation of decisions (Roll vs. Hold), dice outcomes,
    accumulated turn points, busts, and running scores.

    Args:
        p1: Player 1 Contender (moves first).
        p2: Player 2 Contender (moves second).
        seed: Random seed for match commentary.
        target_score: Winning threshold (standard: 100).
        verbose: If True, prints log to console.

    Returns:
        Formatted string containing the complete match transcript.
    """
    lines: List[str] = []

    def log(msg: str = "") -> None:
        lines.append(msg)
        if verbose:
            print(msg)

    rng = np.random.default_rng(seed)
    s1: int = 0
    s2: int = 0
    turn_num: int = 1

    log("=" * 72)
    log(f"SHOWCASE MATCH: {p1.name} (P1) vs. {p2.name} (P2)")
    log(f"Target Score: {target_score} | Seed: {seed}")
    log("=" * 72)

    while s1 < target_score and s2 < target_score:
        # Player 1's Turn
        log(f"\n[Turn {turn_num:02d} | P1: {p1.name}] Current Bank: {s1} (Opponent: {s2})")
        turn_score = 0
        roll_count = 0

        while True:
            # Action choice
            obs = np.array([s1, s2, turn_score], dtype=np.int32)
            if turn_score == 0:
                action = 1
            elif s1 + turn_score >= target_score:
                action = 0
            elif p1.action_table is not None:
                action = int(p1.action_table[s1, s2, turn_score])
            else:
                action = p1.policy_fn(obs)

            if action == 0:
                s1 += turn_score
                log(f"  -> Decision: HOLD (Banked {turn_score} pts). New Score: {s1}")
                break

            roll_count += 1
            roll = int(rng.integers(1, 7))
            log(f"  -> Roll #{roll_count}: rolled [{roll}]", )
            if roll == 1:
                log(f"     BUST! Lost {turn_score} unbanked turn points. Score remains: {s1}")
                turn_score = 0
                break

            turn_score += roll
            log(f"     Accumulated turn points: {turn_score} (Potential total: {s1 + turn_score})")
            if s1 + turn_score >= target_score:
                s1 += turn_score
                log(f"  -> Immediate Win Reached! Total Score: {s1}")
                break

        if s1 >= target_score:
            log(f"\n*** GAME OVER: {p1.name} WINS with {s1} points in {turn_num} turns! ***")
            break

        # Player 2's Turn
        log(f"\n[Turn {turn_num:02d} | P2: {p2.name}] Current Bank: {s2} (Opponent: {s1})")
        turn_score = 0
        roll_count = 0

        while True:
            obs = np.array([s2, s1, turn_score], dtype=np.int32)
            if turn_score == 0:
                action = 1
            elif s2 + turn_score >= target_score:
                action = 0
            elif p2.action_table is not None:
                action = int(p2.action_table[s2, s1, turn_score])
            else:
                action = p2.policy_fn(obs)

            if action == 0:
                s2 += turn_score
                log(f"  -> Decision: HOLD (Banked {turn_score} pts). New Score: {s2}")
                break

            roll_count += 1
            roll = int(rng.integers(1, 7))
            log(f"  -> Roll #{roll_count}: rolled [{roll}]")
            if roll == 1:
                log(f"     BUST! Lost {turn_score} unbanked turn points. Score remains: {s2}")
                turn_score = 0
                break

            turn_score += roll
            log(f"     Accumulated turn points: {turn_score} (Potential total: {s2 + turn_score})")
            if s2 + turn_score >= target_score:
                s2 += turn_score
                log(f"  -> Immediate Win Reached! Total Score: {s2}")
                break

        if s2 >= target_score:
            log(f"\n*** GAME OVER: {p2.name} WINS with {s2} points in {turn_num} turns! ***")
            break

        turn_num += 1

    log("=" * 72)
    return "\n".join(lines)


def main() -> None:
    """Command-line interface for the Pig 1v1 Round-Robin Tournament."""
    parser = argparse.ArgumentParser(
        description="Run 1v1 Round-Robin Tournament for Pig Reinforcement Learning Agents."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10_000,
        help="Number of games per pair (half as P1, half as P2; default: 10,000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_GAME_CONFIG.default_seed,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a single annotated showcase match in the console instead of full tournament.",
    )
    parser.add_argument(
        "--p1",
        type=str,
        default="Afterstate Tabular Q",
        help="Contender name for Player 1 in demo match (default: 'Afterstate Tabular Q').",
    )
    parser.add_argument(
        "--p2",
        type=str,
        default="DQN (MLP [128, 128])",
        help="Contender name for Player 2 in demo match (default: 'DQN (MLP [128, 128])').",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Directory to save generated tournament heatmap.",
    )

    args = parser.parse_args()

    # Load all contenders
    contenders = load_contenders()

    if args.demo:
        # Locate requested contenders for demo
        contender_map = {c.name.lower(): c for c in contenders}
        p1_obj = contender_map.get(args.p1.lower())
        p2_obj = contender_map.get(args.p2.lower())

        if not p1_obj or not p2_obj:
            available = list(contender_map.keys())
            raise ValueError(
                f"Contenders '{args.p1}' or '{args.p2}' not found. Available: {available}"
            )

        # Precompute tables if needed
        precompute_policy_tables([p1_obj, p2_obj])
        play_demo_match(p1_obj, p2_obj, seed=args.seed, verbose=True)
        return

    # Run full tournament
    result = run_tournament(
        contenders=contenders,
        episodes_per_pair=args.episodes,
        seed=args.seed,
        verbose=True,
    )

    # Plot and save heatmap
    output_heatmap = args.output_dir / "round_robin_heatmap.png"
    plot_tournament_heatmap(result, output_path=output_heatmap)


if __name__ == "__main__":
    main()
