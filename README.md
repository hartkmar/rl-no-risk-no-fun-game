# No Risk, No Fun: Reinforcement Learning for the Dice Game "Pig"

**Authors / Team:** Martin Hartken, Fabian Löw, Hans-Georg Rutz  
**Program:** Certificate of Advanced Studies (CAS) — Reinforcement Learning Project (Oct./Nov. 2026)  
**Repository:** `rl-no-risk-no-fun-game`

An end-to-end Reinforcement Learning (RL) study benchmarking classical heuristics, tabular value methods, and deep neural network agents (**DQN** and **PPO**) on the stochastic jeopardy dice game **Pig** (100-point target).

---

## 1. Problem Formulation (Markov Decision Process)

In **Pig**, two players race to be the first to reach **100 banked points**. On each turn, a player repeatedly rolls a fair six-sided die:
- Rolling **`2–6`** adds the face value to the current `turn_score`.
- Rolling **`1`** (*Pig / Bust*) forfeits all unbanked `turn_score` for that turn and passes the die to the opponent.
- Choosing **`Hold`** banks `turn_score` into the player's permanent `agent_score` and passes the die.

We model the game as an episodic, undiscounted ($\gamma = 1.0$) **Markov Decision Process (MDP)** implemented in `src/envs/pig_env.py`:
- **State Space ($S$):** Discrete 3-tuple `(agent_score, opponent_score, turn_score)` $\in \{0, \dots, 100\}^3$ (normalized to `[0.0, 1.0]` for neural network policies).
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

## 4. Repository Structure

```text
rl-no-risk-no-fun-game/
├── configs/
│   └── game_config.py                           # Central MDP & reproducibility configuration
├── notebooks/
│   ├── dicegame_single_agent_V1_20261116.ipynb  # Preliminary Study 1: Initial prototype [DE]
│   ├── dicegame_single_agent_V2_20261120.ipynb  # Preliminary Study 1: Single-Agent Q-Learning [DE/EN]
│   ├── dicegame_multi_agent_V1_20261116.ipynb   # Preliminary Study 2: Initial prototype [DE]
│   ├── dicegame_multi_agent_V2_20261120.ipynb   # Preliminary Study 2: Two-Player Self-Play [DE/EN]
│   ├── pig_rl_complete_study.ipynb              # Self-contained end-to-end Master Notebook (Sections 1–8)
│   └── pig_rl_round_robin_tournament.ipynb      # Showcase Notebook: 1v1 Round-Robin Tournament & Elo (Thin Wrapper)
├── reports/
│   ├── final_project_report_pig_rl.md           # Full technical report with theory, results & XAI analysis
│   └── figures/                                 # Publication-ready 300-DPI visualizations
│       ├── tabular_q_policy_heatmap.png
│       ├── dqn_policy_heatmap.png
│       ├── ppo_policy_heatmap.png
│       ├── ablation_study_comparison.png
│       └── round_robin_heatmap.png
├── src/
│   ├── agents/
│   │   ├── tabular_q.py                         # Afterstate Tabular Q-Learning agent class
│   │   ├── train_tabular_q.py                   # Afterstate Tabular Q training & evaluation script
│   │   ├── train_dqn.py                         # Stable-Baselines3 DQN training script
│   │   ├── train_ppo.py                         # Stable-Baselines3 PPO training script
│   │   └── train_shaping_q.py                   # Reward Shaping ablation training & evaluation script
│   ├── envs/
│   │   ├── pig_env.py                           # Custom Gymnasium Pig MDP environment (sparse rewards)
│   │   ├── shaping_env.py                       # Competitive Pig environment with dense reward shaping
│   │   └── wrappers.py                          # [0, 1] observation normalization wrapper
│   └── utils/
│   │   ├── verify_env.py                        # Gymnasium environment sanity verification
│   │   ├── evaluate.py                          # Deterministic multi-episode evaluator & baselines
│   │   ├── benchmark_opponents.py               # Hold-at-20 vs. Hold-at-25 zero-shot tournament
│   │   ├── tournament.py                        # Modular 1v1 Round-Robin tournament engine & Elo rating
│   │   ├── visualize_policy.py                  # Tabular Q heatmap generator
│   │   ├── visualize_dqn_policy.py              # DQN heatmap generator
│   │   ├── visualize_ppo_policy.py              # PPO heatmap generator
│   │   └── plot_ablation_results.py             # Reward Shaping ablation chart generator
├── requirements.txt                             # Pinned Python dependencies
└── README.md
```

---

## 5. Setup & Reproducibility Guide

### Option A: Modular Python Scripts (CLI / PyCharm)

**1. Environment Setup (Windows PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Train Agents First (Required Execution Order)**
> **Important:** Trained model weights (`runs/`) are excluded from Git via `.gitignore`. Run the three training scripts below **first** to generate `runs/tabular_q/q_table.npy`, `runs/dqn/dqn_pig_model.zip`, and `runs/ppo/ppo_pig_model.zip` before running any visualization or cross-opponent benchmark scripts.

```powershell
# 1. Train Afterstate Tabular Q-Learning (200,000 episodes)
python -m src.agents.train_tabular_q

# 2. Train Deep Q-Network / DQN (600,000 timesteps)
python -m src.agents.train_dqn

# 3. Train Proximal Policy Optimization / PPO (600,000 timesteps)
python -m src.agents.train_ppo

# 4. Run Reward Shaping Ablation Study (100,000 episodes)
python -m src.agents.train_shaping_q
```

**3. Generate Policy Heatmaps, Ablation Chart & Cross-Opponent Benchmarks**
```powershell
# 1. Generate all three policy heatmaps & the ablation chart into reports/figures/
python -m src.utils.visualize_policy
python -m src.utils.visualize_dqn_policy
python -m src.utils.visualize_ppo_policy
python -m src.utils.plot_ablation_results

# 2. Run the 10,000-episode zero-shot generalization tournament (Hold-at-20 vs. Hold-at-25)
python -m src.utils.benchmark_opponents

# 3. Run the full 1v1 Round-Robin tournament (150,000 balanced games, Elo ratings & heatmap)
python -m src.utils.tournament

# Optional: Run an annotated move-by-move showcase match in the terminal
python -m src.utils.tournament --demo --p1 "Afterstate Tabular Q" --p2 "DQN (MLP [128, 128])"
```

---

### Option B: Interactive Jupyter Notebooks (Purpose, Lineage & How to Run)

For teammates, evaluators, or reviewers preferring an interactive notebook workflow without executing CLI scripts, the repository provides standalone Jupyter Notebooks in the `notebooks/` directory.

#### 1. Notebook Overview & Study Lineage

| Notebook | Purpose & RL Focus | Status & Lineage |
| :--- | :--- | :--- |
| **`notebooks/pig_rl_complete_study.ipynb`** | **Canonical Master Study:** 100% self-contained end-to-end reproduction of the complete benchmark (Sections 1–8: Gymnasium MDP, heuristic baselines, Afterstate Tabular Q, SB3 DQN, SB3 PPO, 300-DPI policy heatmaps, zero-shot generalization vs. `Hold-at-25`, and dense reward-shaping ablation). Every reported metric matches our primary CLI benchmarks identically to two decimal places (`seed = 42`). | **Production Master** (standalone, execution time `~25–40 min` on CPU). |
| **`notebooks/pig_rl_round_robin_tournament.ipynb`** | **1v1 Round-Robin Tournament & Elo Study:** 6-contender round-robin tournament across 150,000 games with symmetric 50/50 first-player balancing, Bradley-Terry Elo ratings, publication-ready 300-DPI heatmap, and annotated showcase match. | **Thin-Wrapper Showcase** (imports `src/utils/tournament.py`, execution time `~35 s` on CPU with trained models in `runs/`). |
| **`notebooks/dicegame_single_agent_V2_20261120.ipynb`** | **Preliminary Study 1 (Single-Agent Exploration):** Isolated single-player setting without an opponent investigating tabular Q-learning convergence, exploration rates $\epsilon \in \{0.0, 0.2, 1.0\}$, and dense intermediate reward shaping. Fully bilingual (`[DE]` / `[ENG]`). | **Standalone V2** (evolved from original `V1_20261116` with parameter bugfixes and English translations). |
| **`notebooks/dicegame_multi_agent_V2_20261120.ipynb`** | **Preliminary Study 2 (Multi-Agent Self-Play):** Alternating two-player self-play (`DiceGame2P`) with dual independent Q-tables (`Q_agent1`, `Q_agent2`) over 100,000 games. Empirically demonstrates the structural first-player advantage (~53.5% vs. ~46.5%) and motivates benchmarking against fixed baselines. Fully bilingual (`[DE]` / `[ENG]`). | **Standalone V2** (evolved from original `V1_20261116` with plot/loop fixes and English translations). |

> **Historical Note on V1 Prototypes:** The initial exploratory prototypes (`notebooks/dicegame_single_agent_V1_20261116.ipynb` and `notebooks/dicegame_multi_agent_V1_20261116.ipynb`) are preserved in `notebooks/` as historical milestones documenting the early development trajectory.

#### 2. How to Run the Notebooks

The three primary exploratory and benchmark notebooks (`pig_rl_complete_study.ipynb`, `dicegame_single_agent_V2_20261120.ipynb`, and `dicegame_multi_agent_V2_20261120.ipynb`) are completely self-contained and run standalone without requiring prior CLI training runs. The tournament notebook `pig_rl_round_robin_tournament.ipynb` acts as a lean showcase wrapper utilizing the trained models from `runs/` (produced in Option A, Step 2)—note that all results, leaderboards, and the 300-DPI heatmap are already pre-rendered and saved inside the notebook:

* **Method 1 (Recommended — PyCharm with linked GitHub repository):**
  1. Open the project in PyCharm.
  2. In the Project tool window, navigate to `notebooks/` and double-click the desired `.ipynb` notebook.
  3. In the top-right corner of the notebook editor, verify that the project's local virtual environment (`.venv`) is selected as the Jupyter kernel.
  4. Click **Run All** (or **Restart Kernel and Run All Cells**) to execute the study sequentially.

* **Method 2 (IDE-Agnostic via Terminal & Browser):**
  1. Activate the local virtual environment:
     ```powershell
     # Windows PowerShell:
     .\.venv\Scripts\Activate.ps1

     # Linux / macOS:
     source .venv/bin/activate
     ```
  2. Launch Jupyter from the project root:
     ```bash
     jupyter lab
     # or:
     jupyter notebook
     ```
  3. Navigate to `notebooks/`, open the target notebook, and select **Kernel -> Restart Kernel and Run All Cells...**.

* **Method 3 (Alternative Environments — VS Code & Google Colab):**
  * **VS Code:** Install the *Jupyter* extension, open the `.ipynb` file, select the local `.venv` Python kernel in the top-right kernel picker, and click **Run All**.
  * **Google Colab:** Because the standalone notebooks are self-contained and require no external local files, they can be opened and run directly in Google Colab via their GitHub repository URL.

#### 3. Publication Reports & PDF Release Strategy

> [!NOTE]
> To maintain a clean and lightweight Git history, binary document exports (`.pdf`, `.html`, `.docx`) are strictly excluded from version control (`exports/` and `exportToHTML/` are ignored via `.gitignore`). The final comprehensive project reports (in English and German) as well as publication-ready PDF exports of the four production notebooks are provided directly as official release assets under GitHub Release **[`v1.0.0`](https://github.com/hartkmar/rl-no-risk-no-fun-game/releases/tag/v1.0.0)**.
