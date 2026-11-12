# rl-no-risk-no-fun-game



# RL: No Risk, No Fun – Dice Game Agent

A Reinforcement Learning project dedicated to modeling and solving a two-player risk-reward dice game, also known as Pig (*push-your-luck* mechanic).

## Game Rules & Theoretical Background
Two players take turns rolling a standard six-sided die to be the first to reach 100 points. During each turn, the active player chooses between two discrete actions after a roll:
* **Roll (Risk):** Roll the die again to increase the temporary turn score—accepting the risk of losing all accumulated points for the current turn if a `1` is rolled.
* **Hold (Bank):** Permanently add the current turn score to the player's total bank and pass the turn to the opponent.

*Game Theory Context:* This game mechanic corresponds to the classic jeopardy dice game **"Pig"**, which serves as an established benchmark in Artificial Intelligence research for Markov Decision Processes (MDPs) and optimal sequential decision-making under uncertainty (cf. Neller & Presser, 2004).

## Project Structure
* `configs/` – Hyperparameter and environment configurations
* `notebooks/` – Exploratory data analysis and policy visualizations
* `src/envs/` – Custom Farama Gymnasium environment for the dice game
* `src/agents/` – Implementations of RL agents (Tabular Q-Learning, DQN, PPO)
* `src/utils/` – Helper modules for evaluation metrics and plotting
* `runs/` – Local training logs and model checkpoints (excluded via `.gitignore`)

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt