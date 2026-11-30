# No Risk, No Fun: Reinforcement Learning for the Dice Game "Pig"

**Authors / Team:** Martin Hartken, Fabian Löw, Hans-Georg Rutz  
**Program:** Certificate of Advanced Studies (CAS) — Reinforcement Learning Project (Oct./Nov. 2026)  
**Repository:** `rl-no-risk-no-fun-game`

An end-to-end Reinforcement Learning (RL) study benchmarking classical heuristics, tabular value methods, and deep neural network agents (**DQN** and **PPO**) on the stochastic jeopardy dice game **Pig** (100-point target).

**Table of Contents:**
- [1. Problem Formulation (Markov Decision Process)](#1-problem-formulation-markov-decision-process)
- [2. Benchmark Results (10,000 Episodes Each, seed=42)](#2-benchmark-results-10000-episodes-each-seed42)
  - [A. In-Distribution Leaderboard (vs. Hold-at-20 Opponent)](#a-in-distribution-leaderboard-vs-hold-at-20-opponent)
  - [B. Zero-Shot Cross-Opponent Generalization (Hold-at-20 vs. Hold-at-25)](#b-zero-shot-cross-opponent-generalization-hold-at-20-vs-hold-at-25)
  - [C. Reward Shaping Ablation Study (Sparse vs. Dense Intermediate Rewards)](#c-reward-shaping-ablation-study-sparse-vs-dense-intermediate-rewards)
  - [D. Extended Head-to-Head Evaluation: 1v1 Round-Robin Tournament](#d-extended-head-to-head-evaluation-1v1-round-robin-tournament)
- [3. Learned Policy Visualizations (Decision Threshold Heatmaps)](#3-learned-policy-visualizations-decision-threshold-heatmaps)
- [4. Repository Structure & System Architecture](#4-repository-structure--system-architecture)
- [5. Setup & Reproducibility Guide](#5-setup--reproducibility-guide)
  - [Option A: Modular Python Scripts (CLI / PyCharm)](#option-a-modular-python-scripts-cli--pycharm)
  - [Option B: Interactive Jupyter Notebooks (Purpose, Lineage & Environment Guide)](#option-b-interactive-jupyter-notebooks-purpose-lineage--environment-guide)
- [6. Appendix: Glossary & Abbreviations](#6-appendix-glossary--abbreviations)
  - [A. Key Reinforcement Learning, Evaluation & Game-Theory Concepts](#a-key-reinforcement-learning-evaluation--game-theory-concepts)
  - [B. Abbreviations & Technical Notation](#b-abbreviations--technical-notation)

---

## 1. Problem Formulation (Markov Decision Process)

In **Pig**, two players race to be the first to reach **100 banked points**. On each turn, a player repeatedly rolls a fair six-sided die:
- Rolling **`2–6`** adds the face value to the current `turn_score`.
- Rolling **`1`** (*Pig / Bust*) forfeits all unbanked `turn_score` for that turn and passes the die to the opponent.
- Choosing **`Hold`** banks `turn_score` into the player's permanent `agent_score` and passes the die.

We model the game as an episodic, undiscounted ($\gamma = 1.0$) **Markov Decision Process (MDP)** implemented in `src/envs/pig_env.py`:
- **State Space ($S$):** Discrete 3-tuple `(agent_score, opponent_score, turn_score)` $\in \{0, \dots, 100\}^3$ (normalized to `[0.0, 1.0]` for neural network policies via `src/envs/wrappers.py`).
- **Action Space ($A$):** Discrete binary choice `{0: Hold, 1: Roll}`.
- **Reward Function ($R$):** Sparse terminal reward (`+1.0` for winning, `-1.0` for losing, `0.0` for all intermediate steps).

---

## 2. Benchmark Results (10,000 Episodes Each, `seed=42`)

### A. In-Distribution Leaderboard (vs. `Hold-at-20` Opponent)

| Rank | Agent / Strategy | RL Paradigm | Win Rate | Mean Reward | Avg Steps |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **Afterstate Tabular Q-Learning** | Model-Assisted Value Table | **57.44%** | **+0.1488** | 42.0 |
| **2** | **DQN (`MLP [128, 128]`)** | Off-Policy Deep Value RL | **56.03%** | **+0.1206** | 43.7 |
| **3** | **PPO (`MLP [128, 128]`)** | On-Policy Actor-Critic RL | **53.71%** | **+0.0742** | 41.7 |
| **4** | **Hold-at-20 Heuristic** | Static Rule Baseline | 53.10% | +0.0620 | 40.8 |
| **5** | **Naive Tabular Q-Learning** | Unstructured Value Table | 38.06% | -0.2388 | — |
| **6** | **Random Policy** | Uniform Random Baseline | 0.33% | -0.9934 | — |
| **7** | **Tabular Q (+ Reward Shaping)** | Dense Shaping Ablation | 0.20% | — | — |

### B. Zero-Shot Cross-Opponent Generalization (`Hold-at-20` vs. `Hold-at-25`)

All agents were trained **exclusively** against `Hold-at-20` and evaluated *without retraining* against an aggressive `Hold-at-25` opponent:

| Agent / Strategy | vs. `Hold-at-20` | vs. `Hold-at-25` | Delta | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **DQN (`MLP [128, 128]`)** | 56.03% (#2) | **52.37% (#1)** | -3.66% | **Best overall generalist** via smooth function approximation. |
| **Hold-at-20 Heuristic** | 53.10% (#4) | 51.97% (#2) | -1.13% | Static mathematical break-even baseline. |
| **PPO (`MLP [128, 128]`)** | 53.71% (#3) | 51.49% (#3) | -2.22% | Smooth diagonal policy outperforms Tabular Q on unseen scores. |
| **Afterstate Tabular Q** | **57.44% (#1)** | 50.47% (#4) | -6.97% | Best specialist on known opponent states; drops on unvisited cells. |

### C. Reward Shaping Ablation Study (Sparse vs. Dense Intermediate Rewards)

Motivated by our preliminary exploratory studies, we tested adding a small dense banking bonus (`+0.05` on every non-terminal `Hold`, $\gamma = 0.95$, `100,000` episodes) in `src/envs/shaping_env.py` and `src/agents/train_shaping_q.py`. Instead of accelerating learning, dense shaping triggers **Reward Hacking (Behavioral Collapse)**: the agent farms immediate banking bonuses prematurely and loses over **99.7%** of matches against `Hold-at-20` (`0.20%` CLI / `0.25%` seeded notebook vs. `57.44%` with sparse terminal rewards).

![Reward Shaping Ablation Study](reports/figures/ablation_study_comparison.png)

> **Reproducibility Note (CLI vs. Standalone Notebook):** Running `notebooks/pig_rl_complete_study.ipynb` reproduces every primary CLI benchmark metric (`57.44%`, `56.03%`, `53.71%`, `53.10%`, and all four zero-shot `Hold-at-25` win rates) identically to two decimal places. Minor sub-percentage differences occur only on unseeded CLI runs vs. seeded (`seed=42`) notebook runs (`Random: 0.33% vs. 0.40%`, `Naive Q: 38.06% vs. 39.18%`, `Reward Shaping: 0.20% vs. 0.25%`).

### D. Extended Head-to-Head Evaluation: 1v1 Round-Robin Tournament

To rigorously evaluate how all learned policies and baselines perform when facing one another directly—and to eliminate both the single-opponent bias and the structural first-player advantage—we execute a complete **Symmetric 1v1 Round-Robin Tournament** (`src/utils/tournament.py`).

Every pairing of the 6 contenders plays **10,000 games** with strict **50/50 First-Player Balancing** (5,000 games as Player 1, 5,000 games as Player 2; $150,000$ games total, `seed=42`). Overall skill is quantified via **Bradley-Terry Maximum Likelihood Estimation (MLE)** Elo ratings centered at 1500.0:

| Rank | Contender / Agent | Strategic Type | Bradley-Terry Elo | Overall Win Rate |
| :---: | :--- | :--- | :---: | :---: |
| **1** | **Afterstate Tabular Q** | Model-Assisted 2D Table | **1570.1** | **59.21%** |
| **2** | **Hold-at-25 Heuristic** | Aggressive Static Rule | **1567.9** | **58.87%** |
| **3** | **DQN (`MLP [128, 128]`)** | Deep Q-Network (SB3) | **1565.8** | **58.54%** |
| **4** | **PPO (`MLP [128, 128]`)** | Actor-Critic Policy Gradient | **1552.1** | **56.43%** |
| **5** | **Hold-at-20 Heuristic** | Classical Break-Even Baseline | **1550.6** | **56.19%** |
| **6** | **Random Policy** | Uniform Stochastic Baseline | **1193.5** | **10.75%** |

![Pairwise Win-Rate Matrix & Elo Rankings](reports/figures/round_robin_heatmap.png)

#### Key Analytical Takeaways:
1. **Quantitative First-Player Shift ($-2.5$ to $-3.2$ pp):** In the single-agent `PigEnv` setup where the agent always moved first, win rates against `Hold-at-20` were $57.44\%$ (Afterstate Q), $56.03\%$ (DQN), and $53.71\%$ (PPO). Under balanced 50/50 starting conditions, these drop to $54.23\%$, $53.17\%$, and $51.20\%$, respectively. This $-2.5$ to $-3.2$ percentage-point shift (mean $\approx -2.9$ pp; up to $-3.4$ pp vs. Hold-at-25) perfectly confirms the structural first-player advantage ($\approx 53.5\% \text{ vs. } 46.5\%$) observed in our multi-agent self-play study (`notebooks/dicegame_multi_agent_V2_20261120.ipynb`).
2. **Condorcet Winner vs. Elo Winner (Opponent Overfitting):** `Hold-at-25` is the *Condorcet winner* of the tournament—it wins $>50\%$ against every single contender in head-to-head play ($52.35\%$ vs. Afterstate Q, $51.05\%$ vs. DQN, $51.56\%$ vs. PPO). However, `Afterstate Tabular Q` achieves the highest Elo (1570.1) and highest total win rate ($59.21\%$) because it crushes the rest of the field with larger margins ($52.72\%$ vs. DQN, $53.60\%$ vs. PPO, $54.23\%$ vs. Hold-at-20). Its lone weakness is against `Hold-at-25` ($47.65\%$), confirming that training exclusively against `Hold-at-20` caused tabular decision boundaries to overfit that specific threshold.
3. **Statistical Parity & OOD Random Play:** With $N = 10,000$ games per pair, the binomial 95% confidence interval is narrow ($\pm 0.98\%$). The Top 3 contenders span a mere $0.67$ percentage points, demonstrating near parity at the top level. Against irrational `Random Policy` play, smooth neural approximations (PPO: $90.32\%$, DQN: $89.10\%$) and simple heuristics (Hold-at-20: $90.36\%$, Hold-at-25: $88.59\%$) outperform discrete tabular Q-learning ($87.87\%$), highlighting the value of continuous policy regularization on out-of-distribution transitions.

---

## 3. Learned Policy Visualizations (Decision Threshold Heatmaps)

Each heatmap displays the minimum `turn_score` at which the agent chooses **`Hold`** across every `(Opponent Score, Agent Score)` combination. The dashed white contour marks the classical **`Hold-at-20`** heuristic.

### 1. Afterstate Tabular Q-Learning (`57.44%` vs. Hold-at-20)
*Captures exact optimal thresholds along visited opponent score bands (`0`, `20–25`, `40–48`, `60–72`, `80–95`), while retaining unvisited vertical gaps between them.*

![Afterstate Tabular Q Policy Heatmap](reports/figures/tabular_q_policy_heatmap.png)

### 2. Deep Q-Network — DQN `MLP [128, 128]` (`56.03%` vs. Hold-at-20 | `52.37%` #1 vs. Hold-at-25)
*Generalizes smoothly across the entire state space, learning a clear diagonal boundary between aggressive catch-up mode (bottom-right) and conservative lead protection (top-left).*

![DQN Policy Heatmap](reports/figures/dqn_policy_heatmap.png)

### 3. Proximal Policy Optimization — PPO `MLP [128, 128]` (`53.71%` vs. Hold-at-20 | `51.49%` vs. Hold-at-25)
*Learns an almost linear diagonal decision boundary with zero out-of-distribution artifacts.*

![PPO Policy Heatmap](reports/figures/ppo_policy_heatmap.png)

---

## 4. Repository Structure & System Architecture

```text
rl-no-risk-no-fun-game/
├── configs/
│   ├── __init__.py                              # Package marker
│   └── game_config.py                           # Central immutable GameConfig & default parameters
├── notebooks/
│   ├── dicegame_single_agent_V1_20261116.ipynb  # Preliminary Study 1: Initial prototype [DE]
│   ├── dicegame_single_agent_V2_20261120.ipynb  # Preliminary Study 1: Single-Agent Q-Learning [DE/EN] (Standalone)
│   ├── dicegame_multi_agent_V1_20261116.ipynb   # Preliminary Study 2: Initial prototype [DE]
│   ├── dicegame_multi_agent_V2_20261120.ipynb   # Preliminary Study 2: Two-Player Self-Play [DE/EN] (Standalone)
│   ├── pig_rl_complete_study.ipynb              # Production Master Study: Sections 1–8 (100% Standalone)
│   └── pig_rl_round_robin_tournament.ipynb      # Showcase Notebook: 1v1 Round-Robin & Elo (Thin Wrapper)
├── reports/
│   ├── final_project_report_pig_rl.md           # Full technical report with theory, results & XAI analysis
│   └── figures/                                 # Publication-ready 300-DPI visualizations
│       ├── tabular_q_policy_heatmap.png
│       ├── dqn_policy_heatmap.png
│       ├── ppo_policy_heatmap.png
│       ├── ablation_study_comparison.png
│       └── round_robin_heatmap.png
├── src/
│   ├── __init__.py                              # Top-level source package marker
│   ├── agents/
│   │   ├── __init__.py                          # Agents package marker
│   │   ├── tabular_q.py                         # TabularQLearningAgent with 2D afterstate value learning
│   │   ├── train_tabular_q.py                   # Afterstate Tabular Q training & benchmark runner
│   │   ├── train_dqn.py                         # Stable-Baselines3 DQN training & benchmark runner
│   │   ├── train_ppo.py                         # Stable-Baselines3 PPO training & benchmark runner
│   │   └── train_shaping_q.py                   # Reward Shaping ablation training & evaluation script
│   ├── envs/
│   │   ├── __init__.py                          # Environments package marker
│   │   ├── pig_env.py                           # Custom Gymnasium PigEnv MDP (sparse rewards, 100 pts)
│   │   ├── shaping_env.py                       # MultiplayerPigEnvWithShaping (dense Hold reward ablation)
│   │   └── wrappers.py                          # NormalizedObservationWrapper (scales states to [0.0, 1.0])
│   └── utils/
│       ├── __init__.py                          # Utilities package marker
│       ├── verify_env.py                        # Farama Gymnasium check_env() validator & sanity check
│       ├── evaluate.py                          # Deterministic multi-episode policy evaluator & baselines
│       ├── benchmark_opponents.py               # Zero-shot cross-opponent generalization (vs. Hold-20 & 25)
│       ├── tournament.py                        # Modular 1v1 Round-Robin engine, policy caching & Elo solver
│       ├── visualize_policy.py                  # Tabular Q 2D threshold extractor & heatmap generator
│       ├── visualize_dqn_policy.py              # DQN 2D vectorized threshold extractor & heatmap generator
│       ├── visualize_ppo_policy.py              # PPO 2D vectorized threshold extractor & heatmap generator
│       └── plot_ablation_results.py             # Reward Shaping ablation summary bar chart generator
├── requirements.txt                             # Pinned Python dependencies
└── README.md
```

### Module & Dataflow Reference Architecture

The diagram below illustrates how configuration, environment wrappers, agent learners, artifacts, and evaluation engines connect across the codebase:

```text
               +---------------------------+
               |  configs/game_config.py   |  (Target: 100, Sparse Rewards: +1/-1, Seed: 42)
               +-------------+-------------+
                             |
         +-------------------+-------------------+
         |                                       |
         v                                       v
+------------------+                   +--------------------+
| src/envs/pig_env |                   | src/envs/shaping_  |
| .py (Gymnasium)  |                   | env.py (Ablation)  |
+--------+---------+                   +---------+----------+
         |                                       |
         +--------------------+                  v
         |                    |         +-------------------+
         v                    v         | src/agents/train_ |
+------------------+  +---------------+ | shaping_q.py      |
| Direct [0, 100]  |  | src/envs/     | +---------+---------+
| Observation      |  | wrappers.py   |           |
+--------+---------+  | [0.0, 1.0]^3  |           v
         |            +-------+-------+ +-------------------+
         |                    |         | src/utils/plot_   |
         |                    |         | ablation_results  |
         |                    |         | .py               |
         |                    |         +---------+---------+
         |                    |                   |
         v                    v                   v
+------------------+  +---------------+  [Reward Hacking Plot]
| src/agents/      |  | src/agents/   |  reports/figures/
| train_tabular_q  |  | train_dqn.py  |  ablation_study_
| .py              |  | train_ppo.py  |  comparison.png
+--------+---------+  +-------+-------+
         |                    |
         v                    v
  [Artifact: .npy]      [Artifacts: .zip]
  runs/tabular_q/       runs/dqn/, runs/ppo/
         |                    |
         +----------+---------+
                    |
    +---------------+---------------+-----------------------+
    |                               |                       |
    v                               v                       v
+-----------------------+ +--------------------+ +--------------------+
| src/utils/visualize_  | | src/utils/         | | src/utils/         |
| *_policy.py           | | benchmark_         | | tournament.py      |
| (Tabular / DQN / PPO) | | opponents.py       | | (150,000 Games)    |
+-----------+-----------+ +---------+----------+ +----------+---------+
            |                       |                       |
            v                       v                       v
  [Decision Heatmaps]     [Hold-20 vs Hold-25   [1v1 Win-Rate Matrix &
  reports/figures/        Benchmark Tables]     Bradley-Terry Elo Heatmap]
  {tabular_q,dqn,ppo}_                          reports/figures/
  policy_heatmap.png                            round_robin_heatmap.png
```

| Source Module | Primary Responsibility | Key Imports / Dependencies | Generated Artifacts / Outputs |
| :--- | :--- | :--- | :--- |
| `configs/game_config.py` | Immutable MDP hyperparameters & default seeds | `dataclasses` | `DEFAULT_GAME_CONFIG` singleton |
| `src/envs/pig_env.py` | Two-player Pig MDP implementation (Gymnasium API) | `gymnasium`, `configs/game_config.py` | State `[s_agent, s_opp, turn]`, Sparse reward |
| `src/envs/wrappers.py` | Scales integer state to continuous $[0.0, 1.0]^3$ | `gymnasium.ObservationWrapper` | Normalized observation tensor for Deep RL |
| `src/envs/shaping_env.py` | Intermediate reward shaping test environment | `random` | Intermediate $+0.05$ bonus on Hold |
| `src/agents/tabular_q.py` | Tabular agent with Sutton & Barto 2D Afterstate updates | `configs/game_config.py`, `pig_env.py` | Class `TabularQLearningAgent` |
| `src/agents/train_tabular_q.py`| Trains 2D Afterstate Tabular Q (200k episodes) | `src/agents/tabular_q.py`, `pig_env.py` | `runs/tabular_q/q_table.npy` |
| `src/agents/train_dqn.py` | Off-policy deep Q-learning training (600k steps) | `stable_baselines3.DQN`, `wrappers.py` | `runs/dqn/dqn_pig_model.zip` |
| `src/agents/train_ppo.py` | On-policy actor-critic training (600k steps) | `stable_baselines3.PPO`, `wrappers.py` | `runs/ppo/ppo_pig_model.zip` |
| `src/agents/train_shaping_q.py`| Dense reward shaping ablation experiment | `src/envs/shaping_env.py` | Demonstrates behavioral collapse ($0.20\%$) |
| `src/utils/verify_env.py` | Formal Gymnasium environment contract validator | `gymnasium.utils.env_checker` | Standard compliance confirmation |
| `src/utils/evaluate.py` | Multi-episode evaluator & static heuristic policies | `src/envs/pig_env.py` | Function `evaluate_policy()`, `Hold-at-N` |
| `src/utils/benchmark_opponents.py` | Zero-shot OOD cross-evaluation (Hold-20 vs. Hold-25) | `stable_baselines3`, `src/agents/tabular_q.py`| Cross-opponent win rate delta report |
| `src/utils/tournament.py` | 1v1 Round-Robin engine, policy caching & Elo solver | `stable_baselines3`, `torch`, `seaborn` | `reports/figures/round_robin_heatmap.png` |
| `src/utils/visualize_policy.py` | Extracts tabular threshold matrix and plots 2D heatmap | `configs/game_config.py`, `matplotlib` | `reports/figures/tabular_q_policy_heatmap.png`|
| `src/utils/visualize_dqn_policy.py`| Batched vectorized state sweep & DQN decision heatmap | `stable_baselines3.DQN`, `matplotlib` | `reports/figures/dqn_policy_heatmap.png` |
| `src/utils/visualize_ppo_policy.py`| Batched vectorized state sweep & PPO decision heatmap | `stable_baselines3.PPO`, `matplotlib` | `reports/figures/ppo_policy_heatmap.png` |
| `src/utils/plot_ablation_results.py`| Plots sparse vs. dense reward shaping comparison | `matplotlib`, `pandas` | `reports/figures/ablation_study_comparison.png`|

---

## 5. Setup & Reproducibility Guide

### Option A: Modular Python Scripts (CLI / PyCharm)

All modular scripts must be executed from the **repository root directory** using the module flag (`python -m <module>`). This ensures proper relative imports across `configs/` and `src/`. In PyCharm, run these commands directly inside the integrated PyCharm Terminal (with active `.venv`), or configure a PyCharm Run Configuration using **Module name** mode (instead of *Script path*) with *Working directory = repository root*.

**1. Clone Repository & Setup Virtual Environment**
```powershell
# Clone the repository
git clone https://github.com/hartkmar/rl-no-risk-no-fun-game.git
cd rl-no-risk-no-fun-game

# Windows PowerShell:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Linux / macOS:
# python3 -m venv .venv
# source .venv/bin/activate
# pip install -r requirements.txt
```

**2. Verify Environment Compliance**
```powershell
python -m src.utils.verify_env
```

**3. Train All Reinforcement Learning Agents (Required Order)**
> **Execution Precedence:** Trained model artifacts are stored under `runs/` (ignored by Git). You must run the training scripts **before** executing evaluation, visualization, or tournament scripts.

```powershell
# 1. Train Afterstate Tabular Q-Learning (200,000 episodes | ~2-3 min)
python -m src.agents.train_tabular_q

# 2. Train Deep Q-Network / DQN (600,000 timesteps | ~10-15 min CPU)
python -m src.agents.train_dqn

# 3. Train Proximal Policy Optimization / PPO (600,000 timesteps | ~10-15 min CPU)
python -m src.agents.train_ppo

# 4. Run Reward Shaping Ablation Study (100,000 episodes | ~30 s)
python -m src.agents.train_shaping_q
```

**4. Generate Policy Decision Heatmaps & Ablation Figure**
```powershell
# Generate all 300-DPI publication figures in reports/figures/
python -m src.utils.visualize_policy
python -m src.utils.visualize_dqn_policy
python -m src.utils.visualize_ppo_policy
python -m src.utils.plot_ablation_results
```

**5. Execute Zero-Shot Benchmark & Round-Robin Tournament**
```powershell
# 1. Run zero-shot cross-opponent evaluation (10,000 episodes vs. Hold-20 and Hold-25)
python -m src.utils.benchmark_opponents

# 2. Run full 1v1 Round-Robin Tournament (150,000 balanced games, Elo & heatmap)
python -m src.utils.tournament

# Optional: Run a quick smoke test (200 games/pair)
# python -m src.utils.tournament --episodes 200

# Optional: Watch an annotated move-by-move terminal showcase match
python -m src.utils.tournament --demo --p1 "Afterstate Tabular Q" --p2 "DQN (MLP [128, 128])"
```

---

### Option B: Interactive Jupyter Notebooks (Purpose, Lineage & Environment Guide)

For users preferring an interactive visual workflow without manual command-line execution, the repository contains 4 production notebooks in `notebooks/` (plus 2 archived V1 exploratory prototypes).

#### 1. Notebook Overview & Study Lineage

| Notebook | Purpose & Technical Scope | Architectural Role & Runtime |
| :--- | :--- | :--- |
| **`notebooks/pig_rl_complete_study.ipynb`** | **Canonical Master Study:** End-to-end reproduction of the full investigation (Gymnasium MDP, classical baselines, Afterstate Tabular Q, SB3 DQN, SB3 PPO, decision heatmaps, zero-shot generalization vs. `Hold-at-25`, and dense shaping ablation). Matches every CLI benchmark metric to two decimal places (`seed=42`). | **100% Self-Contained Master** (requires no external files, runtime `~25–40 min` on CPU). |
| **`notebooks/pig_rl_round_robin_tournament.ipynb`** | **1v1 Round-Robin Tournament Showcase:** 6-contender tournament across 150,000 games with 50/50 first-player balancing, policy precomputation assertion check, Bradley-Terry Elo leaderboard, 300-DPI heatmap, and move-by-move match transcript. | **Thin-Wrapper Showcase** (imports `src/utils/tournament.py` and `runs/`, runtime `~35 s` on CPU; all outputs pre-rendered). |
| **`notebooks/dicegame_single_agent_V2_20261120.ipynb`** | **Preliminary Study 1 (Single-Agent Exploration):** Isolated single-player setting without an opponent investigating tabular Q-learning convergence, exploration rates $\epsilon \in \{0.0, 0.2, 1.0\}$, and dense intermediate reward shaping. Fully bilingual (`[DE]` / `[ENG]`). | **100% Self-Contained V2** (evolved from exploratory prototype `V1_20261116`, standalone). |
| **`notebooks/dicegame_multi_agent_V2_20261120.ipynb`** | **Preliminary Study 2 (Multi-Agent Self-Play):** Alternating two-player self-play (`DiceGame2P`) with dual independent Q-tables (`Q_agent1`, `Q_agent2`) over 100,000 games. Empirically demonstrates the structural first-player advantage (~53.5% vs. ~46.5%). Fully bilingual (`[DE]` / `[ENG]`). | **100% Self-Contained V2** (evolved from exploratory prototype `V1_20261116`, standalone). |

> **Standalone vs. Thin Wrapper Distinction:** The three production notebooks `pig_rl_complete_study.ipynb`, `dicegame_single_agent_V2_20261120.ipynb`, and `dicegame_multi_agent_V2_20261120.ipynb` are **100% self-contained**: they define their own environments and training loops in-cell and can be executed without any external code files. In contrast, `pig_rl_round_robin_tournament.ipynb` is an intentional **thin-wrapper showcase**: it imports the production module `src.utils.tournament` and pre-trained checkpoints from `runs/` to avoid code duplication. However, all tables, logs, and figures are **already pre-rendered and saved in the repository**, allowing immediate inspection without re-running.

#### 2. Environment Execution Guide (4 Supported Environments)

##### Method 1: PyCharm (Recommended for Full Repository Workflow)
1. Open the cloned `rl-no-risk-no-fun-game` repository in PyCharm.
2. Configure the Python interpreter: navigate to **Settings -> Project: rl-no-risk-no-fun-game -> Python Interpreter**, click **Add Interpreter -> Existing**, and point to `.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` (macOS/Linux) *(created via Option A, Step 1)*.
3. Open any `.ipynb` file in `notebooks/`. Ensure the `.venv` kernel is selected in the top-right toolbar.
4. Click **Run All** (or execute cells interactively with `Shift + Enter`).

##### Method 2: Visual Studio Code
1. Open the project folder in VS Code (`File -> Open Folder...`).
2. Ensure the **Jupyter** extension (`ms-toolsai.jupyter`) and **Python** extension are installed.
3. Open the target notebook from `notebooks/`.
4. Click **Select Kernel** in the top-right corner, select **Python Environments...**, and choose the local `.venv` *(created via Option A, Step 1)*.
5. Click **Run All** at the top of the notebook.

##### Method 3: Local JupyterLab / Terminal Browser
1. Activate your virtual environment *(created via Option A, Step 1)*:
   ```powershell
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1

   # Linux / macOS:
   source .venv/bin/activate
   ```
2. Start JupyterLab from the project root directory:
   ```bash
   jupyter lab
   ```
3. In the JupyterLab file browser, navigate into `notebooks/`, open the desired notebook, and click **Kernel -> Restart Kernel and Run All Cells...**.

##### Method 4: Google Colab (Zero-Installation Browser Execution)
* **For Standalone Notebooks (`pig_rl_complete_study.ipynb`, `dicegame_single_agent_V2_20261120.ipynb`, `dicegame_multi_agent_V2_20261120.ipynb`):**
  1. Open [Google Colab](https://colab.research.google.com/).
  2. Select the **GitHub** tab, enter the repository URL `https://github.com/hartkmar/rl-no-risk-no-fun-game`, and select the notebook.
  3. The first code cell in `pig_rl_complete_study.ipynb` includes a commented `%pip install -q gymnasium stable-baselines3 matplotlib numpy` snippet—uncomment it to install dependencies in Colab's ephemeral container (the two `V2` exploratory notebooks use only standard pre-installed Colab packages).
  4. Select **Runtime -> Run all**.
* **For Tournament Showcase (`pig_rl_round_robin_tournament.ipynb`):**
  1. Because this notebook is a thin wrapper requiring `src/` and pre-trained weights in `runs/` (which are excluded from Git), first clone the repository and train the agents inside Colab by running a top cell:
     ```python
     !git clone https://github.com/hartkmar/rl-no-risk-no-fun-game.git
     %cd rl-no-risk-no-fun-game
     %pip install -r requirements.txt
     !python -m src.agents.train_tabular_q
     !python -m src.agents.train_dqn
     !python -m src.agents.train_ppo
     ```
  2. Alternatively, view the pre-rendered outputs directly on GitHub or Colab without re-running.

#### 3. Publication Reports & PDF Release Strategy

> [!NOTE]
> To maintain a clean and lightweight Git history, binary document exports (`.pdf`, `.html`, `.docx`) are strictly excluded from version control (`exports/` and `exportToHTML/` are ignored via `.gitignore`). A PDF version of this project README, the final comprehensive project reports (in English and German), as well as publication-ready PDF exports of the four production notebooks are provided directly as official release assets under GitHub Release **[`v1.0.0`](https://github.com/hartkmar/rl-no-risk-no-fun-game/releases/tag/v1.0.0)**.

---

## 6. Appendix: Glossary & Abbreviations

### A. Key Reinforcement Learning, Evaluation & Game-Theory Concepts

| Concept / Term | Definition & Project Context |
| :--- | :--- |
| **Ablation Study** | Systematic experimental methodology isolating the effect of a specific design component. Here, we ablated the reward structure by comparing sparse terminal feedback ($+1.0 / -1.0$) against dense $+0.05$ intermediate Hold shaping. |
| **Afterstate Value Learning** | Model-assisted tabular RL technique (Sutton & Barto, Sec. 6.8). By evaluating the post-decision state immediately after an action (e.g., banking points or busting passes the turn to a 2D $(p_{\text{agent}}, p_{\text{opp}})$ state), the state space is compressed from $1,030,301$ to $10,201$ states, speeding up convergence. |
| **Bradley-Terry Model (MLE Elo)** | Statistical maximum-likelihood model for paired comparisons. Computes global, order-independent skill ratings (Elo, centered at 1500.0) from a pairwise tournament win-rate matrix using regularized Newton-Raphson optimization. |
| **Condorcet Winner** | In social choice and game theory, a candidate or policy that beats every other contender in direct head-to-head comparison ($>50\%$ win rate). In our tournament, `Hold-at-25` is the Condorcet winner despite ranking second in overall Elo. |
| **First-Player Balancing (50/50)** | Symmetric evaluation protocol where each pair plays an even number of games, alternating who moves first ($50\%$ as Player 1, $50\%$ as Player 2) to eliminate Pig's structural opening advantage. |
| **Opponent Overfitting** | Policy degradation caused by optimizing decision boundaries exclusively against one fixed opponent pattern (here, `Hold-at-20`), leaving the policy vulnerable to different thresholds (such as `Hold-at-25`). |
| **Out-of-Distribution (OOD) States** | State-action trajectories rarely or never encountered during training (e.g., uncommon scoreboard combinations induced by aggressive `Hold-at-25` pushes or irrational `Random Policy` play). |
| **Reward Shaping & Reward Hacking** | Augmenting an MDP with dense intermediate rewards. In competitive Pig, a $+0.05$ banking bonus induces *behavioral collapse*: the agent exploits the immediate bonus and ignores the terminal objective, collapsing win rate to $0.20\%$. |
| **Round-Robin Tournament** | Tournament format where every participant plays against every other contender. With $k = 6$ contenders, all $\binom{6}{2} = 15$ pairs are evaluated across $10,000$ balanced games each ($150,000$ total games). |
| **Sparse Terminal Reward** | Canonical MDP reward policy granting feedback strictly at terminal transitions ($+1.0$ win, $-1.0$ loss, $0.0$ intermediate steps) with undiscounted returns ($\gamma = 1.0$). |
| **Thin Wrapper vs. Standalone Notebook** | A *Standalone Notebook* embeds all environment logic, training algorithms, and plotting in-cell without external file dependencies. A *Thin Wrapper* imports production modules (`src/`) and saved checkpoints (`runs/`) to eliminate code duplication. |
| **Zero-Shot Cross-Opponent Generalization** | Evaluating a fixed, pre-trained policy against an unseen opponent strategy without retraining or fine-tuning, probing generalizability across game-state distributions. |

### B. Abbreviations & Technical Notation

| Abbreviation / Symbol | Meaning & Project Context |
| :--- | :--- |
| **CAS** | Certificate of Advanced Studies (ZHAW executive education program). |
| **CI** | Confidence Interval. At $N = 10,000$ games per pairing, the binomial 95% CI near $p=0.50$ is $\pm 0.98\%$. |
| **CLI** | Command-Line Interface (executing scripts via `python -m <module>`). |
| **DPI** | Dots Per Inch (publication-grade figure rasterization standard; set to 300 DPI for all saved figures). |
| **DQN** | Deep Q-Network. Off-policy deep reinforcement learning algorithm using experience replay and target networks. |
| **MDP** | Markov Decision Process. Mathematical framework $(S, A, P, R, \gamma)$ modeling decision making; here $\gamma = 1.0$ (undiscounted). |
| **MLE** | Maximum Likelihood Estimation. Statistical optimization principle used in the Bradley-Terry Elo solver. |
| **MLP [128, 128]** | Multi-Layer Perceptron neural network architecture with two hidden layers containing 128 units each. |
| **OOD** | Out-of-Distribution. Refers to evaluations on unseen game distributions. |
| **pp** | Percentage Points. Absolute arithmetic difference between two percentages (e.g., $57.44\% - 54.23\% = 3.21$ pp). |
| **PPO** | Proximal Policy Optimization. On-policy actor-critic algorithm utilizing a clipped surrogate objective. |
| **RL** | Reinforcement Learning. Machine learning paradigm optimizing actions through trial-and-error environment interaction. |
| **SB3** | Stable-Baselines3. Reliable PyTorch-based reinforcement learning library implementing DQN and PPO. |
| **XAI** | Explainable Artificial Intelligence. Strategy interpretability achieved via 2D decision threshold heatmaps. |
