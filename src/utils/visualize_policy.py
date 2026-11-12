"""Visualize the learned Tabular Q-Learning policy as a 2D decision threshold heatmap."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from configs.game_config import DEFAULT_GAME_CONFIG


def compute_hold_thresholds(q_table: np.ndarray, target_score: int = 100) -> np.ndarray:
    """Extract the minimum turn score at which Hold (0) >= Roll (1) for each (agent, opp) state."""
    thresholds = np.zeros((target_score, target_score), dtype=np.int32)

    for p_agent in range(target_score):
        for p_opp in range(target_score):
            max_needed = target_score - p_agent
            chosen_threshold = max_needed
            for turn_score in range(1, max_needed + 1):
                if turn_score >= max_needed:
                    chosen_threshold = max_needed
                    break
                q_hold, q_roll = q_table[p_agent, p_opp, turn_score]
                if q_hold >= q_roll:
                    chosen_threshold = turn_score
                    break
            thresholds[p_agent, p_opp] = chosen_threshold

    return thresholds


def main() -> None:
    """Load the trained Q-table, print key strategic thresholds, and save a heatmap figure."""
    q_table_path = Path("runs/tabular_q/q_table.npy")
    if not q_table_path.exists():
        raise FileNotFoundError(
            f"Could not find {q_table_path}. Run 'python -m src.agents.train_tabular_q' first."
        )

    q_table = np.load(q_table_path)
    target = DEFAULT_GAME_CONFIG.target_score
    thresholds = compute_hold_thresholds(q_table, target_score=target)

    # Print concrete example decisions from the learned policy
    print("--- Learned Strategic Hold Thresholds (Selected Scoreboards) ---")
    examples = [
        (0, 0, "Opening turn (0 vs. 0)"),
        (50, 50, "Mid-game tie (50 vs. 50)"),
        (50, 92, "Trailing badly (50 vs. 92 -> comeback mode)"),
        (85, 40, "Comfortable lead (85 vs. 40 -> play safe)"),
    ]
    for p_a, p_o, label in examples:
        print(f"  {label:<45}: Hold at >= {thresholds[p_a, p_o]:2d} turn points")

    # Plot 2D Heatmap
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(
        thresholds,
        origin="lower",
        cmap="viridis",
        aspect="auto",
        vmin=1,
        vmax=40,
    )

    # Overlay a dashed white contour line at threshold = 20 (the static baseline)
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
        "(Afterstate Tabular Q-Learning | Win Rate: 57.44%)",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Opponent Banked Score", fontsize=11)
    ax.set_ylabel("Agent Banked Score", fontsize=11)

    output_path = Path("reports/figures/tabular_q_policy_heatmap.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[SAVED] Policy heatmap saved to: {output_path}")


if __name__ == "__main__":
    main()