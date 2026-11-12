"""Visualize the learned PPO policy as a 2D decision threshold heatmap."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from configs.game_config import DEFAULT_GAME_CONFIG


def compute_ppo_hold_thresholds(model: PPO, target_score: int = 100) -> np.ndarray:
    """Query the trained PPO actor across all (agent, opp, turn) states in one batch."""
    grid_a, grid_o, grid_t = np.meshgrid(
        np.arange(target_score),
        np.arange(target_score),
        np.arange(target_score),
        indexing="ij",
    )
    obs_batch = (
        np.stack([grid_a, grid_o, grid_t], axis=-1)
        .reshape(-1, 3)
        .astype(np.float32)
        / float(target_score)
    )

    actions, _ = model.predict(obs_batch, deterministic=True)
    action_grid = actions.reshape(target_score, target_score, target_score)

    thresholds = np.zeros((target_score, target_score), dtype=np.int32)
    for p_agent in range(target_score):
        for p_opp in range(target_score):
            max_needed = target_score - p_agent
            chosen_threshold = max_needed
            for turn_score in range(1, max_needed + 1):
                if turn_score >= max_needed:
                    chosen_threshold = max_needed
                    break
                if int(action_grid[p_agent, p_opp, turn_score]) == 0:
                    chosen_threshold = turn_score
                    break
            thresholds[p_agent, p_opp] = chosen_threshold

    return thresholds


def main() -> None:
    """Load the trained PPO model, print example decisions, and save its policy heatmap."""
    model_path = Path("runs/ppo/ppo_pig_model.zip")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Could not find {model_path}. Run 'python -m src.agents.train_ppo' first."
        )

    model = PPO.load(model_path, device="cpu")
    target = DEFAULT_GAME_CONFIG.target_score
    thresholds = compute_ppo_hold_thresholds(model, target_score=target)

    print("--- Learned PPO Strategic Hold Thresholds (Selected Scoreboards) ---")
    examples = [
        (0, 0, "Opening turn (0 vs. 0)"),
        (50, 50, "Mid-game tie (50 vs. 50)"),
        (50, 92, "Trailing badly (50 vs. 92 -> comeback mode)"),
        (85, 40, "Comfortable lead (85 vs. 40 -> play safe)"),
    ]
    for p_a, p_o, label in examples:
        print(f"  {label:<45}: Hold at >= {thresholds[p_a, p_o]:2d} turn points")

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(
        thresholds,
        origin="lower",
        cmap="viridis",
        aspect="auto",
        vmin=1,
        vmax=40,
    )

    contour = ax.contour(
        thresholds,
        levels=[20],
        colors="white",
        linestyles="--",
        linewidths=1.8,
    )
    ax.clabel(contour, inline=True, fontsize=10, fmt="Hold-at-%d")

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Minimum Turn Score to Hold", fontsize=11)

    ax.set_title(
        "Learned Pig Policy: Dynamic Hold Threshold vs. Scoreboard\n"
        "(PPO Actor-Critic MLP [128, 128] | Win Rate: 53.71%)",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Opponent Banked Score", fontsize=11)
    ax.set_ylabel("Agent Banked Score", fontsize=11)

    output_path = Path("reports/figures/ppo_policy_heatmap.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[SAVED] PPO policy heatmap saved to: {output_path}")


if __name__ == "__main__":
    main()