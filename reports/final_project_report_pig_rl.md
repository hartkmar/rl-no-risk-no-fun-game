# No Risk, No Fun: Reinforcement Learning for the Dice Game "Pig"
**CAS Reinforcement Learning — Final Project Report (Oct./Nov. 2026)**

**Authors:** Martin Hartken, Fabian Löw, Hans-Georg Rutz

---

## Table of Contents
- [1. Executive Summary & Initial Situation (Ausgangslage)](#1-executive-summary--initial-situation-ausgangslage)
  - [1.1 Core Research Questions](#11-core-research-questions)
- [2. Comprehensive Mathematical Formulation of the Markov Decision Process (PigEnv)](#2-comprehensive-mathematical-formulation-of-the-markov-decision-process-pigenv)
  - [2.1 Summary Table of the PigEnv MDP](#21-summary-table-of-the-pigenv-mdp)
  - [2.2 Detailed Breakdown of Each MDP Component](#22-detailed-breakdown-of-each-mdp-component)
- [3. Training Phases, Epochs & Key Hyperparameters Explained](#3-training-phases-epochs--key-hyperparameters-explained)
  - [3.1 Comprehensive Algorithmic & Hyperparameter Comparison Table](#31-comprehensive-algorithmic--hyperparameter-comparison-table)
  - [3.2 Core Training Mechanics & Jargon Explained Step-by-Step](#32-core-training-mechanics--jargon-explained-step-by-step)
- [4. Deep-Dive into All 6 Strategies (With Concrete Game Examples & Intuition Boxes)](#4-deep-dive-into-all-6-strategies-with-concrete-game-examples--intuition-boxes)
  - [4.1 Strategy 1: Random Agent (Lower-Bound Baseline)](#41-strategy-1-random-agent-lower-bound-baseline)
  - [4.2 Strategy 2: Hold-at-20 Heuristic (Classical Mathematical Baseline)](#42-strategy-2-hold-at-20-heuristic-classical-mathematical-baseline)
  - [4.3 Strategy 3: Naive Tabular Q-Learning (3D State-Action Table)](#43-strategy-3-naive-tabular-q-learning-3d-state-action-table)
  - [4.4 Strategy 4: Afterstate Tabular Q-Learning (2D Domain-Informed Compression)](#44-strategy-4-afterstate-tabular-q-learning-2d-domain-informed-compression)
  - [4.5 Strategy 5: Deep Q-Network (DQN — Off-Policy Value-Based Deep RL)](#45-strategy-5-deep-q-network-dqn--off-policy-value-based-deep-rl)
  - [4.6 Strategy 6: Proximal Policy Optimization (PPO — On-Policy Actor-Critic Deep RL)](#46-strategy-6-proximal-policy-optimization-ppo--on-policy-actor-critic-deep-rl)
- [5. Experimental Results, Detailed Table Breakdown & Visual Guide to the 3 Policy Heatmaps](#5-experimental-results-detailed-table-breakdown--visual-guide-to-the-3-policy-heatmaps)
  - [5.1 In-Distribution Benchmark Table & Detailed Interpretation (10,000 Episodes vs. Hold-at-20)](#51-in-distribution-benchmark-table--detailed-interpretation-10000-episodes-vs-hold-at-20)
  - [5.2 Visual Guide & Deep Interpretation of the 3 Policy Heatmaps (reports/figures/)](#52-visual-guide--deep-interpretation-of-the-3-policy-heatmaps-reportsfigures)
  - [5.3 Out-of-Distribution (OOD) / Zero-Shot Stress Test (Hold-at-20 vs. Hold-at-25)](#53-out-of-distribution-ood--zero-shot-stress-test-hold-at-20-vs-hold-at-25)
  - [5.4 Empirical Proof of the "Reward Shaping Trap" (Ablation Study)](#54-empirical-proof-of-the-reward-shaping-trap-ablation-study)
  - [5.5 Extended Head-to-Head Evaluation: 1v1 Round-Robin Tournament & Bradley-Terry Elo](#55-extended-head-to-head-evaluation-1v1-round-robin-tournament--bradley-terry-elo)
- [6. Diagnostic Synthesis: What Worked, What Hit Limits & Why](#6-diagnostic-synthesis-what-worked-what-hit-limits--why)
  - [6.1 What Worked Exceptionally Well — and Why?](#61-what-worked-exceptionally-well--and-why)
  - [6.2 What Problems, Limitations & Boundaries Did We Encounter — and Why?](#62-what-problems-limitations--boundaries-did-we-encounter--and-why)
- [7. Lessons Learned, Future Outlook & Final Conclusion](#7-lessons-learned-future-outlook--final-conclusion)
  - [7.1 Five Actionable Lessons Learned for RL Practitioners](#71-five-actionable-lessons-learned-for-rl-practitioners)
  - [7.2 Future Outlook: Toward Game-Theoretic Nash Equilibrium via Self-Play](#72-future-outlook-toward-game-theoretic-nash-equilibrium-via-self-play)
  - [7.3 Final Conclusion](#73-final-conclusion)
- [8. Verified References & Further Reading](#8-verified-references--further-reading)
- [9. Appendix: Glossary & Abbreviations](#9-appendix-glossary--abbreviations)
  - [A. Key Reinforcement Learning, Evaluation & Game-Theory Concepts](#a-key-reinforcement-learning-evaluation--game-theory-concepts)
  - [B. Abbreviations & Technical Notation](#b-abbreviations--technical-notation)

---

## 1. Executive Summary & Initial Situation (Ausgangslage)

Sequential decision-making under uncertainty lies at the heart of artificial intelligence, financial risk management, and autonomous control. Few tabletop games capture the raw mathematical tension between **greed** and **safety** as cleanly as the jeopardy dice game **"Pig"**, first described in print by John Scarne in 1945 and mathematically analyzed via dynamic programming by [Neller & Presser (2004)](https://cs.gettysburg.edu/projects/pig/).

In Pig, two players race to be the first to bank **$100$ points**. On a player's turn, they repeatedly choose between two actions:
* **`Roll`:** Roll a standard fair six-sided die. Faces $2$ through $6$ are added to a temporary `turn_score`, and the player chooses again. However, rolling a $1$ ("Pig out" or *bust*) immediately wipes out all unbanked points accumulated during that turn and hands the die to the opponent.
* **`Hold`:** Permanently bank the current `turn_score` into the player's safe total (`agent_score`) and pass the turn to the opponent.

What makes Pig a premier benchmark for **Reinforcement Learning (RL)** is the interplay of three challenges:
1. **High Stochasticity (Statistical Noise / *"Rauschen"*):** Because every roll carries a $\frac{1}{6} \approx 16.67\%$ probability of catastrophic turn loss, a strategically brilliant decision can still result in an immediate bust, while a reckless decision can be rewarded by a lucky streak of sixes.
2. **Delayed, Sparse Credit Assignment:** Securing $20$ points on Turn 3 does not guarantee victory; only crossing the $100$-point threshold before the opponent matters.
3. **Dynamic Context Dependence:** The optimal risk appetite shifts dramatically depending on the scoreboard. Holding at $20$ points is sensible at the start of a game ($0$ to $0$), overly risky when leading $92$ to $40$ (where only $8$ points are needed to win), and guaranteed suicide when trailing $50$ to $96$ (where the opponent is likely to win on their very next turn).

### 1.1 Core Research Questions

This study investigates four interconnected research questions across classical heuristic baselines, tabular Temporal-Difference (TD) learning, and modern Deep Reinforcement Learning:

1. **Learning from Sparse Terminal Signals:** Can RL agents learn dynamic, score-aware risk-management strategies purely from terminal win/loss rewards ($+1.0$ for victory, $-1.0$ for defeat, $0.0$ otherwise) that significantly outperform the classic mathematical `Hold-at-20` heuristic?
2. **Domain Structure vs. Neural Function Approximation:** How does domain-informed state-space compression—specifically **Afterstate Tabular Q-Learning** ([Sutton & Barto, 2018](http://incompleteideas.net/book/the-book-2nd.html))—compare against continuous neural network function approximation via **Deep Q-Networks (DQN)** ([Mnih et al., 2015](https://doi.org/10.1038/nature14236)) and **Proximal Policy Optimization (PPO)** ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347))?
3. **Zero-Shot Out-of-Distribution (OOD) Generalization:** What happens when agents trained exclusively against a stationary `Hold-at-20` opponent are evaluated *zero-shot* (without retraining) against a more aggressive `Hold-at-25` opponent? Which paradigm proves more resilient when the opponent's score distribution shifts?
4. **Symmetric Head-to-Head Evaluation & Tournament Dynamics:** How do agents rank when evaluated in an exhaustive, all-play-all Round-Robin tournament with strictly balanced $50/50$ first-player starts? Does strong performance against a static benchmark (`Hold-at-20`) translate into unexploitable play across diverse opponent types, and does a Condorcet winner emerge under Bradley-Terry Maximum Likelihood Estimation (MLE) Elo ratings?

> 💡 **Simply Explained (Intuition Box): The Dilemma of "Pig" & Statistical Noise (*Rauschen*)**
> Imagine you are on a game show where every time you press a green button (`Roll`), you win between $\$200$ and $\$600$—unless a hidden spinner lands on a skull ($1$ chance in $6$), which erases everything you earned in that round! At any moment, you can press the red button (`Hold`) to lock your round money into a safe vault, and the first contestant to lock away $\$10,000$ ($100$ points) wins the grand prize.
>
> A simple rule of thumb like *"Always stop at $\$2,000$"* (`Hold-at-20`) works decently on average, but it is completely blind to the scoreboard: if your rival already has $\$9,500$ locked in their vault and you only have $\$5,000$, stopping at $\$2,000$ means you hand them the turn and almost certainly lose!
>
> **Why is learning this hard for an AI? Because of "Statistical Noise" (*Rauschen*):** In science and AI, *noise* means random luck that disguises the truth. Imagine tuning an old car radio: the song is the true *signal* (whether a move is smart), and the static hiss is the *noise* (whether the dice happened to roll a lucky $6$ or an unlucky $1$). If a beginner AI makes a smart move, rolls an unlucky $1$, and loses the game, it might falsely conclude that the smart move was bad. Reinforcement Learning is the science of playing hundreds of thousands of games so the static noise cancels out and the true winning melody becomes crystal clear.

---

## 2. Comprehensive Mathematical Formulation of the Markov Decision Process (`PigEnv`)

To compare classical tabular algorithms and neural network agents under identical conditions, we modeled the game as a custom environment (`PigEnv`) adhering to the standard **Gymnasium API** ([Towers et al., 2024](https://gymnasium.farama.org/)).

Mathematically, a **Markov Decision Process (MDP)** ([Sutton & Barto, 2018](http://incompleteideas.net/book/the-book-2nd.html)) is defined by a 5-tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:
* $\mathcal{S}$: The set of all possible **states** (situations the agent can observe).
* $\mathcal{A}$: The set of **actions** available to the agent.
* $\mathcal{P}(s' \mid s, a)$: The **transition probability kernel**, defining the probability of reaching next state $s'$ after taking action $a$ in state $s$.
* $\mathcal{R}(s, a, s')$: The **reward function**, specifying the numerical feedback received after transitioning from $s$ to $s'$.
* $\gamma \in [0, 1]$: The **discount factor**, weighting future rewards relative to immediate rewards.

A system satisfies the **Markov Property** if and only if the conditional probability distribution of future states depends solely on the present state and action, and is conditionally independent of the entire historical trajectory:

$$P(S_{t+1} = s' \mid S_t = s_t, A_t = a_t, S_{t-1} = s_{t-1}, \dots, S_0 = s_0) = P(S_{t+1} = s' \mid S_t = s_t, A_t = a_t)$$

In plain terms: *the current scoreboard contains 100% of the information needed to make an optimal decision; how the players reached that score is irrelevant.*

### 2.1 Summary Table of the `PigEnv` MDP

| MDP Element | Symbol | Mathematical Domain in `PigEnv` | Concrete Implementation & Meaning |
| :--- | :--- | :--- | :--- |
| **State Space (Discrete)** | $\mathcal{S}_{\text{tab}}$ | $\{0, \dots, 100\}^3$ | 3-tuple $(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$ totaling $101^3 = 1,030,301$ discrete states. |
| **State Space (Normalized)** | $\mathcal{S}_{\text{deep}}$ | $[0.0, 1.0]^3 \subset \mathbb{R}^3$ | Continuous vector $\left(\frac{s_{\text{agent}}}{100}, \frac{s_{\text{opp}}}{100}, \frac{s_{\text{turn}}}{100}\right)$ fed into Deep RL neural networks. |
| **Action Space** | $\mathcal{A}$ | $\{0, 1\}$ | Binary choice: $a = 0$ (`Hold` / bank points) or $a = 1$ (`Roll` the die). |
| **Transition Kernel** | $\mathcal{P}(s' \mid s, a)$ | $\mathcal{S} \times \mathcal{A} \times \mathcal{S} \rightarrow [0, 1]$ | Combines fair die probabilities ($\frac{1}{6}$ per face) with the opponent's full turn inside `step()`. |
| **Reward Function** | $\mathcal{R}(s, a, s')$ | $\{-1.0, 0.0, +1.0\}$ | Sparse terminal reward: $+1.0$ if agent reaches $\ge 100$; $-1.0$ if opponent reaches $\ge 100$; $0.0$ otherwise. |
| **Discount Factor** | $\gamma$ | $1.0$ | Undiscounted episodic return; maximizes exact probability of winning the game. |

### 2.2 Detailed Breakdown of Each MDP Component

#### 1. The State Space ($\mathcal{S}$) — Why All Three Coordinates Are Necessary
At every decision step $t$, the agent observes the state tuple $s_t = (s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$:
* $s_{\text{agent}} \in \{0, \dots, 100\}$: The agent's permanently banked score.
* $s_{\text{opp}} \in \{0, \dots, 100\}$: The opponent's permanently banked score.
* $s_{\text{turn}} \in \{0, \dots, 100\}$: The unbanked points accumulated during the current turn (at risk of being lost if a $1$ is rolled).

Omitting any of these three numbers would violate the Markov property:
* Without $s_{\text{turn}}$, the agent wouldn't know how many points it stands to lose on a bust or gain on a `Hold`.
* Without $s_{\text{agent}}$, it wouldn't know how close it is to $100$.
* Without $s_{\text{opp}}$, it wouldn't know whether it is comfortably ahead or desperately behind.

#### 2. The Action Space ($\mathcal{A}$) & Stochastic Transition Dynamics ($\mathcal{P}$)
When the agent selects an action in state $s = (s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$, the environment resolves transitions as follows:

* **Case A — Agent chooses `Roll` ($a = 1$):** A fair die $d \in \{1, 2, 3, 4, 5, 6\}$ is drawn uniformly with probability $\frac{1}{6}$:
  * **Surviving Roll ($d \in \{2, 3, 4, 5, 6\}$, total probability $\frac{5}{6}$):** The turn score increases to $s'_{\text{turn}} = \min(100, s_{\text{turn}} + d)$, while banked scores remain unchanged: $s' = (s_{\text{agent}}, s_{\text{opp}}, s'_{\text{turn}})$. The episode does not terminate ($r = 0.0$), and the agent immediately decides again.
  * **Bust / "Pig Out" ($d = 1$, probability $\frac{1}{6}$):** All unbanked points are lost ($s_{\text{turn}} \leftarrow 0$). The opponent then executes their entire turn inside the same `step()` call, yielding a new opponent score $s'_{\text{opp}}$. If $s'_{\text{opp}} \ge 100$, the game ends in defeat ($r = -1.0$); otherwise, play returns to the agent in state $s' = (s_{\text{agent}}, s'_{\text{opp}}, 0)$ with $r = 0.0$.

* **Case B — Agent chooses `Hold` ($a = 0$):**
  * First, the agent deterministically banks its turn total: $s'_{\text{agent}} = s_{\text{agent}} + s_{\text{turn}}$.
  * **Immediate Agent Victory:** If $s'_{\text{agent}} \ge 100$, the game terminates immediately with reward $r = +1.0$.
  * **Opponent's Turn Execution:** If $s'_{\text{agent}} < 100$, the opponent executes their full turn inside `step()`, advancing from $s_{\text{opp}}$ to $s'_{\text{opp}}$. If $s'_{\text{opp}} \ge 100$, the episode terminates with $r = -1.0$; otherwise, the agent begins its next turn in state $s' = (s'_{\text{agent}}, s'_{\text{opp}}, 0)$ with $r = 0.0$.

**Why encapsulating the opponent's turn inside `step()` preserves the Markov property:** Because the opponent follows a fixed, memoryless, state-dependent policy $\pi_{\text{opp}}(s_{\text{opp}}, s'_{\text{agent}}, s_{\text{opp\_turn}})$ (such as `Hold-at-20`), the probability distribution of the opponent's resulting score $P(s'_{\text{opp}} \mid s_{\text{opp}}, s'_{\text{agent}})$ depends exclusively on the current scoreboard. From the agent's perspective, the opponent is simply part of the environment's stationary stochastic transition kernel $\mathcal{P}(s' \mid s, a)$.

#### 3. Sparse Terminal Rewards ($\mathcal{R}$) vs. The "Reward Shaping Trap"
In many beginner RL projects, designers are tempted to use **Reward Shaping**—giving the agent $+1$ reward for every point it banks during a turn so that it receives frequent positive feedback. In Pig, **reward shaping is a mathematical trap**:
* If you reward points banked per turn and penalize busts, the agent quickly learns to fear losing points. It becomes overly conservative, banking tiny scores of $5$ or $8$ points every turn just to collect safe intermediate rewards.
* Worse, imagine trailing $75$ to $96$. To have any chance of winning the match, the agent *must* try to roll $25$ points in a single turn. A point-rewarded agent will happily bank $10$ points (reaching $85$) to collect $+10$ shaped reward, even though handing the die to an opponent at $96$ results in an almost certain loss of the game!

By strictly using **Sparse Terminal Rewards** ($+1.0$ for winning, $-1.0$ for losing, $0.0$ everywhere else) paired with $\gamma = 1.0$, the expected return $G_t$ from any state $s$ is linearly tied to the exact probability of winning the game $P(\text{Win} \mid s)$:

$$V^\pi(s) = \mathbb{E}_\pi [G_t \mid S_t = s] = (+1.0) \cdot P(\text{Win} \mid s) + (-1.0) \cdot (1 - P(\text{Win} \mid s)) = 2 \cdot P(\text{Win} \mid s) - 1$$

Thus, maximizing the Bellman value $V^\pi(s)$ is $100\%$ mathematically equivalent to maximizing the true probability of winning the game.

#### 4. Why Undiscounted Returns ($\gamma = 1.0$) Are Essential Here
In infinite-horizon tasks (like keeping a pendulum upright forever), a discount factor $\gamma < 1.0$ (e.g., $\gamma = 0.99$) is required to keep the sum of rewards finite. However, Pig is a strictly **finite-horizon episodic game**: every turn that ends in `Hold` increases a player's permanent score by at least $2$ points, guaranteeing termination in a finite number of turns. If we set $\gamma = 0.95$, the agent would value a reckless win on Turn 6 ($0.95^6 \approx 0.735$) much higher than a safe, patient win on Turn 12 ($0.95^{12} \approx 0.540$), distorting its risk management. Setting $\gamma = 1.0$ tells the agent: *a win on Turn 15 is worth the exact same $+1.0$ trophy as a win on Turn 8.*

> 💡 **Simply Explained (Intuition Box): The Markov Property, Reward Traps & $\gamma = 1.0$**
> * **The Markov Property ("Scoreboards Have No Memory"):** Imagine walking into a basketball arena in the 4th quarter. Looking up at the scoreboard, you see: *Home 78, Away 82, Shot Clock 10 seconds*. You do not need to know who scored in the 1st quarter to know what play to call right now. Everything that matters is on the scoreboard. That is the Markov Property!
> * **The Reward Shaping Trap:** Imagine a soccer coach who pays strikers $\$100$ every time they pass the ball safely backward, instead of only paying a bonus when the team actually wins the match. Soon, the players will just pass the ball back and forth in their own half to farm easy money, even when they are losing $0$–$2$ with two minutes left! Giving $+1.0$ only for winning the game prevents the AI from "farming points" and forces it to play solely for victory.
> * **Discount Factor $\gamma = 1.0$ ("A Win is a Win"):** In a tournament, winning a match in overtime gives you the exact same gold medal as winning it in the first ten minutes. Setting $\gamma = 1.0$ ensures the AI cares only about winning the gold medal, not rushing recklessly just to finish faster.

---

## 3. Training Phases, Epochs & Key Hyperparameters Explained

Our experimental journey began with two bilingual exploratory notebooks—**Preliminary Study 1 (`notebooks/dicegame_single_agent_V2_20261120.ipynb`)**, analyzing single-agent tabular Q-learning with dense intermediate rewards across exploration rates $\epsilon \in \{0.0, 0.2, 1.0\}$, and **Preliminary Study 2 (`notebooks/dicegame_multi_agent_V2_20261120.ipynb`)**, demonstrating the structural first-player advantage (~53.2% to ~53.5% vs. ~46.5% to ~46.8%) in alternating two-player play—before progressing systematically across three standardized Gymnasium MDP paradigms:
1. **Phase 1 — Non-Learning Baselines (`Random` & `Hold-at-20`):** Establishing the lower floor and the classical mathematical rule-of-thumb benchmark.
2. **Phase 2 — Tabular Temporal-Difference Learning (`Naive 3D Tabular Q` $\rightarrow$ `Afterstate 2D Tabular Q`):** Discovering how a naive $2.06\text{ million}$-entry lookup table succumbs to the *Curse of Dimensionality* and statistical noise over $200,000$ episodes, and overcoming that barrier by compressing the problem $200\times$ into a $10,201$-state **Afterstate** value table.
3. **Phase 3 — Deep Reinforcement Learning (`DQN` & `PPO` via Stable-Baselines3):** Replacing discrete tables with continuous multi-layer perceptrons (`MLP [128, 128]`) trained for $600,000$ environment timesteps ([Raffin et al., 2021](https://jmlr.org/papers/v22/20-1364.html)) to test whether neural networks can smoothly interpolate across the entire scoreboard.

### 3.1 Comprehensive Algorithmic & Hyperparameter Comparison Table

| Feature / Hyperparameter | 1. Random Agent | 2. Hold-at-20 Heuristic | 3. Naive Tabular Q-Learning | 4. Afterstate Tabular Q | 5. Deep Q-Network (DQN) | 6. Proximal Policy Opt. (PPO) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RL Paradigm** | Non-Learning Baseline | Static Rule-of-Thumb | Tabular Off-Policy TD | Domain-Informed Tabular TD | Deep Off-Policy Value-Based | Deep On-Policy Actor-Critic |
| **State Input Representation** | Ignored | Only $s_{\text{turn}}$ | Discrete 3D $(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$ | Discrete 2D Afterstate $(s'_{\text{agent}}, s_{\text{opp}})$ | Normalized 3D $[0.0, 1.0]^3$ | Normalized 3D $[0.0, 1.0]^3$ |
| **Model Capacity / Size** | $0$ parameters | $1$ threshold ($20$) | $101^3 \times 2 = 2,060,602$ cells | $101 \times 101 = 10,201$ cells | `MLP [128, 128]` ($\approx 17\text{k}$ weights) | Dual `MLP [128, 128]` (Actor + Critic) |
| **Training Budget** | None | None | $200,000$ Episodes | $200,000$ Episodes | $600,000$ Timesteps | $600,000$ Timesteps |
| **Learning Rate ($\alpha$ / `lr`)** | — | — | $\alpha = 0.10$ | Harmonic $\alpha_n = \max(0.005, \frac{1}{4 + 0.15n})$ | $\text{lr} = 3 \times 10^{-4}$ | $\text{lr} = 3 \times 10^{-4}$ |
| **Exploration Mechanism** | Uniform $50/50$ | Deterministic | $\varepsilon$-greedy ($1.0 \rightarrow 0.05$) | $\varepsilon$-greedy ($1.0 \rightarrow 0.05$) | $\varepsilon$-greedy ($1.0 \rightarrow 0.02$) | Stochastic Policy Entropy (`ent_coef = 0.01`) |
| **Memory & Update Style** | — | — | Single-step online table update | Empirical dice sweep (`sync = 1k`) + TD | Replay Buffer ($100\text{k}$), Batch $256$ | Rollout $2048$, Batch $256$, $10$ Epochs |
| **Discount Factor ($\gamma$)** | — | — | $\gamma = 1.0$ | $\gamma = 1.0$ | $\gamma = 1.0$ | $\gamma = 1.0$ (GAE $\lambda = 0.95$) |
| **Primary Strength** | Zero compute | Strong static baseline ($53.10\%$) | Zero domain assumptions | Highest vs. `Hold-at-20` ($57.44\%$) | Best OOD Generalist ($52.37\%$ #1) | Smooth policy surface |
| **Primary Limitation** | Busts constantly ($0.33\%$) | Blind to scoreboard | Curse of Dimensionality ($38.06\%$) | Vertical-stripe overfitting to opponent | Slightly trails Afterstate Q in-dist. | High on-policy dice variance |

---

### 3.2 Core Training Mechanics & Jargon Explained Step-by-Step

#### 1. What is a Hyperparameter? (Parameters vs. Hyperparameters)
In machine learning, there are two kinds of numbers:
* **Model Parameters (Weights / Table Entries):** The millions of internal numbers the AI adjusts *by itself during training* (such as the win-probability values inside a Q-table or the synaptic connection weights inside a neural network).
* **Hyperparameters:** The top-level control dials that **we humans set before training starts** to govern *how* the AI learns—such as how fast it updates its memory (Learning Rate), how curious it is (Exploration $\varepsilon$), how large its brain is (`MLP [128, 128]`), and how long it practices ($200,000$ episodes or $600,000$ timesteps).

#### 2. Stochasticity, Statistical Noise (*"Rauschen"*) & Variance
In a deterministic game like Chess, making the exact same move from the exact same board position always produces the exact same board state. Pig, by contrast, is **stochastic** (governed by randomness).
* **Statistical Noise (*Rauschen*):** Every dice roll injects random luck into the outcome. Even if an agent plays the mathematically perfect move (e.g., rolling again when trailing $80$ to $95$), it will roll a $1$ one-sixth of the time and lose. That random $1$ is *noise*.
* **Variance:** In statistics, *variance* measures how wildly outcomes swing around their average. Because a single turn in Pig can result in $0$ points (on a $1$) or $40+$ points (on a hot streak), the returns in Pig have **extremely high variance**. High variance is dangerous for RL agents because a lucky streak can fool the agent into thinking a reckless move is genius, while an unlucky streak can make it abandon a winning strategy.

#### 3. Training Units: Episodes vs. Timesteps vs. Optimization Epochs
Understanding how training time is measured across tabular and deep RL is essential:
* **An Episode (One Full Game):** An episode starts at score $(0, 0, 0)$ and runs until either the agent or the opponent reaches $\ge 100$ points. Our tabular agents trained for **$200,000$ episodes** (playing $200,000$ complete matches from start to finish).
* **A Timestep (One Single Decision):** Every time it is the agent's turn to choose between `Roll` and `Hold`, that single decision counts as **1 timestep**. Because a typical game of Pig involves roughly $15$ to $25$ decision steps by the agent, our Deep RL budget of **$600,000$ timesteps** corresponds to roughly $25,000$ to $35,000$ complete games—yet each decision is re-studied multiple times via mini-batch updates!
* **An Optimization Epoch (in PPO):** In Proximal Policy Optimization (PPO), the agent first plays the game for `n_steps = 2048` timesteps to fill a temporary notebook (rollout buffer). It then pauses gameplay and reads through those $2,048$ experiences **`n_epochs = 10` times** in small chunks (`batch_size = 256`) to refine its neural network before collecting fresh data.

#### 4. Learning Rate ($\alpha$ or `lr`) — How Fast Should an Agent Change Its Mind?
When an agent experiences an outcome that differs from its expectation (a **Temporal-Difference error** $\delta$), the learning rate $\alpha \in (0, 1]$ dictates how strongly it updates its estimate:

$$V_{\text{new}}(s) \leftarrow V_{\text{old}}(s) + \alpha \cdot \underbrace{\left( \text{Target} - V_{\text{old}}(s) \right)}_{\text{Surprise / TD Error }\delta}$$

* If $\alpha$ is too large (e.g., $\alpha = 0.9$), the agent suffers from *recency bias*: a single unlucky roll of $1$ makes it overwrite thousands of previous games and panic.
* Because Pig has high dice noise, we use cautious learning rates: Robbins-Monro harmonic decay ($\alpha_n \rightarrow 0.005$) for Afterstate Tabular Q, and a tiny Adam step size of $3 \times 10^{-4}$ ($0.0003$) for both DQN and PPO, allowing thousands of noisy outcomes to smoothly average out into true probabilities.

#### 5. Exploration vs. Exploitation & $\varepsilon$-Greedy Decay
At the start of training, an agent knows nothing. If it immediately **exploits** (always picks the first move that happened to win once), it might discover that holding at $5$ points occasionally beats a clumsy opponent, and never dare to roll up to $20$ or $30$ points!
To prevent getting stuck in mediocre habits, we use **$\varepsilon$-Greedy Exploration**:
* With probability $\varepsilon$ (epsilon), the agent ignores its table/network and picks a **random action** (`Roll` or `Hold`) to explore unfamiliar territory.
* With probability $1 - \varepsilon$, it **exploits** its current best action.
* **$\varepsilon$-Decay:** At the start of training, $\varepsilon = 1.0$ ($100\%$ random curiosity). As training progresses, $\varepsilon$ gradually decays down to $0.05$ (for Naive Q and Afterstate Q) or $0.02$ (for DQN), shifting the agent from a curious explorer into a focused grandmaster. During final evaluation ($10,000$ test episodes), exploration is turned off completely ($\varepsilon = 0.0$).

#### 6. Neural Network Architecture (`MLP [128, 128]`) & State Normalization ($[0, 1]^3$)
For DQN and PPO, we replace the discrete lookup table with a **Multi-Layer Perceptron (`MLP [128, 128]`)**:
* **Architecture:** The network takes $3$ input numbers, passes them through a first hidden layer of **$128$ neurons** (with Rectified Linear Unit, $\text{ReLU}(x) = \max(0, x)$, activations), then a second hidden layer of **$128$ neurons**, and finally outputs $2$ values (the Q-values or action probabilities for `Hold` and `Roll`).
* **Why Normalize States to $[0.0, 1.0]^3$?** Raw game scores range from $0$ to $100$. Feeding large, unscaled integers like $(95, 88, 24)$ into a neural network causes large initial matrix multiplications, leading to unstable, exploding gradients during backpropagation. By dividing every coordinate by $100.0$—so $(95, 88, 24)$ becomes $(0.95, 0.88, 0.24)$ inside the unit cube $[0, 1]^3$—all inputs share a uniform scale, enabling fast, smooth convergence.

> 💡 **Simply Explained (Intuition Box): Hyperparameters, Learning Rate, Exploration & Neural Normalization**
> * **Hyperparameters vs. Parameters:** Think of baking a cake. The **hyperparameters** are the oven temperature ($180^\circ\text{C}$) and baking time ($40$ minutes) that *you* set on the dial before closing the oven door. The **parameters** are the millions of microscopic air bubbles and chemical bonds that form *inside* the batter while it bakes!
> * **Learning Rate ($\alpha$) in a Noisy Game:** Imagine you are estimating how good a basketball player is. If they miss one shot and you immediately scream *"They are terrible!"* (high learning rate $\alpha = 1.0$), you are overreacting to random noise. If instead you slightly nudge your rating up or down by $5\%$ after every shot ($\alpha = 0.05$), after $1,000$ shots your rating will reflect their true skill.
> * **Exploration ($\varepsilon$-Decay):** When you move to a new city, during your first week ($\varepsilon = 1.0$) you try a different restaurant every day—even risking a bad meal—just to see what exists. By month six ($\varepsilon = 0.01$), you eat at your favorite spot $99\%$ of the time.
> * **State Normalization ($[0, 1]^3$):** Imagine listening to three teammates talking: one whispers at volume $1$, and another shouts through a megaphone at volume $100$. Dividing all scores by $100$ puts every number at a comfortable "indoor speaking voice" between $0.0$ and $1.0$ so the neural network doesn't get deafened!

---

## 4. Deep-Dive into All 6 Strategies (With Concrete Game Examples & Intuition Boxes)

To understand how each paradigm makes decisions, we examine all six strategies in detail and walk through the exact same high-stakes endgame scenario for each:

> **Shared Game Scenario for All 6 Walkthroughs:**
> Suppose the scoreboard is currently **Agent Score $s_{\text{agent}} = 72$, Opponent Score $s_{\text{opp}} = 88$, and Current Turn Score $s_{\text{turn}} = 19$**, so the state is $s = (72, 88, 19)$.
> * If the agent chooses `Hold`, its banked score becomes $72 + 19 = 91$, and the opponent (who already has $88$ points and only needs $12$ points to reach $100$) gets the die!
> * If the agent chooses `Roll`, it risks losing the $19$ turn points on a $1$, but a roll of $2$–$6$ pushes its turn total to $21$–$25$ (bringing its potential banked score to $93$–$97$, or within striking distance of winning right now!).
> * **How does each of the 6 strategies decide in state $(72, 88, 19)$?**

---

### 4.1 Strategy 1: Random Agent (Lower-Bound Baseline)

#### Technical Mechanism & Mathematical Logic
The Random Agent ignores the state $s = (s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$ entirely and samples an action uniformly at random at every decision step:

$$\pi_{\text{random}}(a = \text{Hold} \mid s) = 0.5, \quad \pi_{\text{random}}(a = \text{Roll} \mid s) = 0.5$$

Why does a $50/50$ coin flip win only **$0.33\%$** of games ($33$ wins in $10,000$ matches) against `Hold-at-20`?
1. On half of its turns, it chooses `Hold` on the very first roll when $s_{\text{turn}}$ is tiny (or after a single roll of $2$–$6$, banking an average of just $4$ points).
2. Even worse, when it happens to build a large turn score (even when $s_{\text{agent}} + s_{\text{turn}} \ge 100$, where pressing `Hold` wins the game on the spot!), it still flips a coin and chooses `Roll` $50\%$ of the time, frequently rolling a $1$ and throwing away guaranteed victories.

#### Walkthrough in Scenario $(72, 88, 19)$
The Random Agent does not look at the $72$, the $88$, or the $19$. It flips a virtual coin: $50\%$ chance it holds at $91$, $50\%$ chance it rolls. Even if it miraculously rolls a $6$ and reaches $s_{\text{turn}} = 25$ (and then $28$, enough to hit $100$!), it still has a $50\%$ chance of refusing to hold and busting!

> 💡 **Simply Explained (Intuition Box): The Random Coin-Flipper**
> Imagine playing Pig with a blindfold on and flipping a quarter before every single roll: Heads you roll, Tails you stop. Even if the game show host yells *"You already have enough points on the table to win the $\$10,000$ grand prize right now—just press Hold!"*, half the time you flip Heads, roll the die anyway, hit a $1$, and lose everything. That is why the Random Agent serves as our "sanity check" floor at $0.33\%$.

---

### 4.2 Strategy 2: Hold-at-20 Heuristic (Classical Mathematical Baseline)

#### Technical Mechanism & Mathematical Logic
The `Hold-at-20` heuristic is the famous mathematical rule of thumb derived from maximizing the **expected points banked in a single isolated turn** (plus an obvious endgame rule: always hold immediately if $s_{\text{agent}} + s_{\text{turn}} \ge 100$):

$$\pi_{\text{Hold-20}}(s) = \begin{cases} \text{Hold} (0), & \text{if } s_{\text{turn}} \ge 20 \text{ or } s_{\text{agent}} + s_{\text{turn}} \ge 100 \\ \text{Roll} (1), & \text{otherwise} \end{cases}$$

**Why exactly $20$?** Suppose you currently hold $s_{\text{turn}}$ points and consider rolling one more time:
* With probability $\frac{5}{6}$, you roll a $2, 3, 4, 5,$ or $6$ (whose average value is $\frac{2+3+4+5+6}{5} = 4.0$ points), gaining an expected $\frac{5}{6} \times 4.0 = \frac{20}{6}$ points.
* With probability $\frac{1}{6}$, you roll a $1$ and lose all $s_{\text{turn}}$ points, costing an expected $-\frac{1}{6} \times s_{\text{turn}}$ points.
* Setting the net expected gain of one more roll to zero yields the break-even threshold:

$$\mathbb{E}[\Delta s_{\text{turn}}] = \frac{5}{6}(4) - \frac{1}{6} s_{\text{turn}} = \frac{20 - s_{\text{turn}}}{6} = 0 \implies s_{\text{turn}}^* = 20$$

For any $s_{\text{turn}} < 20$, rolling again increases your expected turn score; for $s_{\text{turn}} > 20$, rolling again lowers your expected turn score! However, while `Hold-at-20` optimizes *single-turn point expectation*, it completely ignores $s_{\text{opp}}$ (and ignores $s_{\text{agent}}$ until $s_{\text{agent}} + s_{\text{turn}} \ge 100$).

#### Walkthrough in Scenario $(72, 88, 19)$
In state $(72, 88, 19)$, `Hold-at-20` checks if $s_{\text{turn}} \ge 20$. Since $19 < 20$, it rolls once more. Suppose it rolls a $2$, reaching state $(72, 88, 21)$. Now $21 \ge 20$, so `Hold-at-20` **immediately chooses `Hold`**, banking $72 + 21 = 93$ points and passing the die to the opponent who sits at $88$ points! Because the opponent only needs $12$ points to win (and has an over $70\%$ chance of rolling $12$ points without busting), stopping at $21$ turn points here is a fatal strategic blunder caused by being "score-blind."

> 💡 **Simply Explained (Intuition Box): The Cruise-Control Driver (`Hold-at-20`)**
> Think of `Hold-at-20` as a race-car driver who sets their cruise control to exactly $20\text{ mph}$ because a textbook says $20\text{ mph}$ gives the best fuel mileage. That works great in the middle of a long race! But if the rival car is $5$ yards from the finish line (`opponent_score = 88`), staying on cruise control at $20$ instead of flooring the gas pedal (`Roll` all the way to $100$) means you politely watch your rival cross the finish line first.

---

### 4.3 Strategy 3: Naive Tabular Q-Learning (3D State-Action Table)

#### Technical Mechanism & Mathematical Logic
Naive Tabular Q-Learning allocates a giant 3D lookup table $Q(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}}, a)$ with $101 \times 101 \times 101 \times 2 = \mathbf{2,060,602}$ independent floating-point cells initialized to $0.0$. After every transition $(s, a, r, s')$, it applies the standard **Off-Policy Q-Learning update** ([Sutton & Barto, 2018](http://incompleteideas.net/book/the-book-2nd.html)) with learning rate $\alpha = 0.10$ and $\gamma = 1.0$:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a' \in \{0, 1\}} Q(s', a') - Q(s, a) \right]$$

Despite $200,000$ training episodes, Naive Tabular Q achieves only a **$38.06\%$ win rate**—losing heavily to `Hold-at-20`. Why? It falls victim to the **Curse of Dimensionality** compounded by dice noise:
* In $200,000$ episodes (roughly $3.5\text{ million}$ total decision steps), each of the $2,060,602$ table entries is visited an average of fewer than $2$ times—and because games cluster around common paths, over $70\%$ of the table is visited $0$ or $1$ time!
* Furthermore, in a lookup table, cell $(72, 88, 19)$ shares **zero information** with cell $(72, 88, 20)$ or $(71, 88, 19)$. Every single combination of three numbers must be learned from scratch through hundreds of noisy dice rolls.

#### Walkthrough in Scenario $(72, 88, 19)$
When Naive Tabular Q reaches $(72, 88, 19)$, it looks up the two numbers $Q(72, 88, 19, \text{Hold})$ and $Q(72, 88, 19, \text{Roll})$. Because this exact 3-tuple $(72, 88, 19)$ was perhaps visited only twice during all $200,000$ training games—and on one of those two occasions the agent happened to roll a $1$—the cell contains noisy, unconverged garbage values (e.g., $Q(\text{Hold}) = 0.0$, $Q(\text{Roll}) = -0.10$). The agent makes an erratic, near-random choice.

> 💡 **Simply Explained (Intuition Box): The 2-Million-Page Notebook & The "Curse of Dimensionality"**
> Imagine trying to learn Pig by carrying a giant blank notebook with **$2,060,602$ separate boxes**—one box for every possible combination of your score, your rival's score, your turn score, and your choice (`Roll` or `Hold`). Even if you play $200,000$ games, most boxes in your 2-million-box notebook will still be completely blank or only have a single messy tally mark from one lucky or unlucky roll! In AI, when adding extra variables makes your notebook explode into millions of mostly empty boxes, scientists call it the **Curse of Dimensionality**.

---

### 4.4 Strategy 4: Afterstate Tabular Q-Learning (2D Domain-Informed Compression)

#### Technical Mechanism & Mathematical Logic
How can we rescue tabular learning from the $2.06\text{ million}$-cell explosion? By using the concept of **Afterstates** (also called *post-decision states*, [Sutton & Barto, 2018, Chapter 6](http://incompleteideas.net/book/the-book-2nd.html)).

Notice a critical structural property of Pig: whenever the turn passes to the opponent (either because the agent chooses `Hold` or because the agent rolls a $1$), the temporary `turn_score` is wiped back to $0$!
* If the agent is in state $(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$ and chooses **`Hold`**, the state *immediately after its decision* (before the opponent rolls) is deterministically known: the agent's new score is simply $s'_{\text{agent}} = \min(100, s_{\text{agent}} + s_{\text{turn}})$, and the opponent is about to take their turn from $s_{\text{opp}}$.
* Therefore, two completely different 3D states—say $(70, 50, 15)$ and $(60, 50, 25)$—both transition upon `Hold` into the **exact same 2D afterstate** $(85, 50)$!

Instead of learning a 3D table of $2,060,602$ Q-values, Afterstate Tabular Q learns a compact **2D state-value table** $V(s_{\text{agent\_after}}, s_{\text{opp}})$ representing the expected value of passing the dice to the opponent when the scoreboard stands at $(s_{\text{agent\_after}}, s_{\text{opp}})$:
* **Table Size Reduction:** $101 \times 101 = \mathbf{10,201}$ entries—a **$200\times$ compression** compared to Naive 3D Q-Learning!
* **Evaluating `Hold`:** The value of holding in $(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$ is simply looked up directly in the 2D table:

$$Q_{\text{after}}(s, \text{Hold}) = \begin{cases} +1.0, & \text{if } s_{\text{agent}} + s_{\text{turn}} \ge 100 \\ V(s_{\text{agent}} + s_{\text{turn}}, s_{\text{opp}}), & \text{otherwise} \end{cases}$$

* **Evaluating `Roll` via Exact 1-Step Dice Expectation:** Because we know a fair die has probability $\frac{1}{6}$ for each face, we combine the bust afterstate $V(s_{\text{agent}}, s_{\text{opp}})$ (rolling a $1$ passes the turn with zero added points!) with the values of rolling $d \in \{2, 3, 4, 5, 6\}$:

$$Q_{\text{after}}(s, \text{Roll}) = \frac{1}{6} \underbrace{V(s_{\text{agent}}, s_{\text{opp}})}_{\text{Roll } 1\text{ (Bust)}} + \frac{1}{6} \sum_{d=2}^{6} V_{\text{turn}}(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}} + d)$$

With only $10,201$ cells to learn over $200,000$ episodes (harmonic Robbins-Monro step-size decay $\alpha_n \rightarrow 0.005$, score-differential prior, $\varepsilon$: $1.0 \rightarrow 0.05$), every reachable 2D scoreboard cell is visited hundreds of times, turning our tabular agent into the **#1 In-Distribution Champion ($57.44\%$ win rate)**.

#### Walkthrough in Scenario $(72, 88, 19)$
In state $(72, 88, 19)$, Afterstate Tabular Q checks what happens if it chooses `Hold`: it would pass the die at afterstate $(72+19, 88) = (91, 88)$. Looking up cell $V(91, 88)$ in its 2D table, it sees a strongly negative value (around $-0.45$), because passing the turn to a `Hold-at-20` opponent who already has $88$ points usually results in immediate defeat! By contrast, computing the expected value of `Roll` shows that any roll of $2$–$6$ pushes the turn total to $21$–$25$, bringing the agent right to the brink of $100$ (where $s_{\text{agent}} + s_{\text{turn}} \ge 100$ yields $+1.0$). Since $Q(\text{Roll}) > Q(\text{Hold})$, Afterstate Q **boldly chooses `Roll`**—refusing to stop at $19$ (or even $21$) until it reaches $28$ turn points and wins the game at $72 + 28 = 100$!

> 💡 **Simply Explained (Intuition Box): The "Afterstate" Shortcut ($200\times$ Smaller Notebook!)**
> Why did our first notebook fail? Because it treated *"I have $70$ in the bank and $15$ on the table"* and *"I have $60$ in the bank and $25$ on the table"* as two totally unrelated worlds.
>
> **Afterstate Q-Learning** realizes something brilliant: if you press `Hold` in either situation, you end up in the **exact same place**—$85$ points locked in your vault, handing the die to your rival! That state *right after* you lock in your points is called the **Afterstate**. By only keeping a notebook of 2D vault totals $(s_{\text{agent}}, s_{\text{opp}})$ instead of 3D turn totals, the notebook shrinks from **$2,060,602$ boxes down to just $10,201$ boxes**! Now, $200,000$ practice games are more than enough to fill out the notebook with crystal-clear win probabilities.

---

### 4.5 Strategy 5: Deep Q-Network (DQN — Off-Policy Value-Based Deep RL)

#### Technical Mechanism & Mathematical Logic
What if we do not hand-craft an Afterstate table or give the agent the $\frac{1}{6}$ dice probabilities, and instead force it to learn directly from the raw 3-tuple $(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$? To overcome the Curse of Dimensionality without domain tricks, **Deep Q-Networks (DQN)** ([Mnih et al., 2015](https://doi.org/10.1038/nature14236)) replace the lookup table with a parameterized neural network $Q_\theta(s, a)$ (`MLP [128, 128]`) taking normalized continuous inputs $s \in [0.0, 1.0]^3$.

DQN relies on two foundational mechanisms to stabilize neural learning in noisy environments:
1. **Experience Replay Buffer (`buffer_size = 100,000`):** Every decision transition $(s_t, a_t, r_t, s_{t+1})$ is stored in a circular memory buffer of $100,000$ past experiences. During training, the agent samples random mini-batches of `batch_size = 256` uncorrelated transitions from across thousands of past games. Because it learns from historical experiences collected under older policies, DQN is an **Off-Policy** algorithm.
2. **Target Network ($Q_{\theta^-}$):** To prevent the neural network from "chasing its own moving tail" during backpropagation, a separate frozen copy of the network $Q_{\theta^-}$ is used to compute the Bellman target, minimizing the Mean Squared Bellman Error:

$$\mathcal{L}_{\text{DQN}}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \left[ \left( r + \gamma \max_{a' \in \{0, 1\}} Q_{\theta^-}(s', a') - Q_\theta(s, a) \right)^2 \right]$$

**Why DQN excels in Pig ($56.03\%$ vs. `Hold-at-20`, and #1 Generalist at $52.37\%$ vs. `Hold-at-25`):**
* **Noise Smoothing via Replay:** By shuffling $100,000$ past transitions into random mini-batches of $256$, unlucky rolls of $1$ and lucky rolls of $6$ are averaged together across hundreds of updates.
* **Spatial Interpolation:** Because neurons compute smooth linear combinations passed through continuous $\text{ReLU}$ activations, updating the weights for $(0.72, 0.88, 0.19)$ automatically updates the network's surface for neighboring states like $(0.73, 0.87, 0.20)$—even if that exact score combination was never visited!

#### Walkthrough in Scenario $(72, 88, 19)$
The state is normalized to $s = (0.72, 0.88, 0.19)$ and passed forward through the two $128$-neuron hidden layers of $Q_\theta$. The output layer produces two continuous Q-values: $Q_\theta(s, \text{Hold}) \approx -0.41$ and $Q_\theta(s, \text{Roll}) \approx -0.18$. Even though the agent is the underdog when trailing $72$ to $88$, rolling gives a much higher survival chance than holding at $91$. Since $-0.18 > -0.41$, DQN selects **`Roll`**.

> 💡 **Simply Explained (Intuition Box): DQN's "Flashcard Deck" (Experience Replay) & Smooth Brain**
> Instead of a giant grid of isolated boxes, **DQN** uses an artificial brain (`MLP [128, 128]`) that sees the scoreboard as a smooth landscape: it naturally understands that a score of $72$ is almost identical to $73$.
>
> **How does DQN beat dice luck? With a "Flashcard Deck" (*Experience Replay Buffer*):** Imagine that every time you make a move in Pig, you write what happened on a flashcard and toss it into a giant shoebox holding $100,000$ flashcards. After every few moves, you pull out $256$ random flashcards from different games and study them together (`batch_size = 256`). Because you study a shuffled mix of old and new flashcards (**Off-Policy learning**), one unlucky roll of $1$ right now doesn't ruin your brain—it gets balanced out by $255$ other flashcards!

---

### 4.6 Strategy 6: Proximal Policy Optimization (PPO — On-Policy Actor-Critic Deep RL)

#### Technical Mechanism & Mathematical Logic
While DQN learns *action values* $Q(s, a)$ and derives a policy indirectly by picking the maximum, **Proximal Policy Optimization (PPO)** ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) is an **On-Policy Actor-Critic** algorithm that directly optimizes a stochastic policy network:
* **The Actor ($\pi_\theta(a \mid s)$):** An `MLP [128, 128]` network that takes the normalized state $s \in [0, 1]^3$ and outputs the direct probability of choosing `Hold` vs. `Roll`.
* **The Critic ($V_\phi(s)$):** A second `MLP [128, 128]` network that estimates the baseline win value of state $s$.

PPO collects a batch of fresh trajectories (`n_steps = 2048` timesteps) using its current policy (**On-Policy**) and computes the **Generalized Advantage Estimate (GAE, $\lambda = 0.95$)** $\hat{A}_t$, which measures how much better action $a_t$ turned out compared to what the Critic expected:

$$\hat{A}_t \approx r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$$

To prevent a single lucky or unlucky batch of dice rolls from changing the Actor's policy too drastically, PPO optimizes a **Clipped Surrogate Objective** (`clip_range` $\epsilon_{\text{clip}} = 0.20$) over `n_epochs = 10` passes:

$$\mathcal{L}_{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min \left( r_t(\theta) \hat{A}_t, \, \text{clip}\left(r_t(\theta), 1 - \epsilon_{\text{clip}}, 1 + \epsilon_{\text{clip}}\right) \hat{A}_t \right) \right], \quad \text{where } r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$

**Why PPO beats `Hold-at-20` ($53.71\%$), yet trails DQN ($56.03\%$):**
Because PPO is **On-Policy**, it must throw away its $2,048$-step rollout buffer after every update and collect brand-new games. In a high-noise dice game like Pig, a rollout of $2,048$ steps contains only around $80$ to $100$ finished games; if the dice happen to run cold during that window, the advantage estimates $\hat{A}_t$ remain noisier than DQN's $100,000$-step Experience Replay Buffer.

#### Walkthrough in Scenario $(72, 88, 19)$
Feeding $s = (0.72, 0.88, 0.19)$ into PPO's Actor network yields action probabilities $\pi_\theta(\text{Roll} \mid s) = 0.89$ and $\pi_\theta(\text{Hold} \mid s) = 0.11$. During deterministic evaluation (picking the highest-probability action), PPO recognizes the deficit against $88$ and selects **`Roll`**.

> 💡 **Simply Explained (Intuition Box): PPO's "Player & Coach Teamwork" (Actor-Critic & Clipping)**
> Think of **PPO** as a duo working together:
> * **The Actor (The Player):** Stands at the table rolling the dice and deciding whether to `Roll` or `Hold`.
> * **The Critic (The Coach):** Sits on the sideline watching the scoreboard and predicting, *"From this score, we have a $30\%$ chance to win."*
>
> If the Player makes a bold move and wins the game from a tough spot, the Coach says: *"Whoa, that worked way better than I expected (positive Advantage $\hat{A}_t$)! Do that move more often!"*
> **What is "Clipping" (`clip_range = 0.2`)?** The Coach has a strict safety rule: *"Even if a move worked great today, never change your playing style by more than $20\%$ in a single afternoon!"* That safety seatbelt keeps the Player from overreacting to a lucky dice streak. However, because PPO throws away its notes after every practice session (**On-Policy**) instead of keeping a $100,000$-card shoebox like DQN, random dice luck slows it down slightly more than DQN.

---

## 5. Experimental Results, Detailed Table Breakdown & Visual Guide to the 3 Policy Heatmaps

To ensure $100\%$ scientific reproducibility, all six strategies were evaluated over **$10,000$ full games** using a fixed random seed (`seed = 42`), with the evaluated agent acting as Player 1.

### 5.1 In-Distribution Benchmark Table & Detailed Interpretation ($10,000$ Episodes vs. `Hold-at-20`)

| Rank | Strategy / Agent | Paradigm | Win Rate (%) | Mean Terminal Reward | Gap vs. `Hold-at-20` Baseline |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **Afterstate Tabular Q** | Domain-Informed Tabular TD ($200\text{k}$ ep.) | **57.44%** | `+0.1488` | **+4.34%** |
| **2** | **DQN (`MLP [128, 128]`)** | Deep Off-Policy Value-Based ($600\text{k}$ steps) | **56.03%** | `+0.1206` | **+2.93%** |
| **3** | **PPO (`MLP [128, 128]`)** | Deep On-Policy Actor-Critic ($600\text{k}$ steps) | **53.71%** | `+0.0742` | **+0.61%** |
| **4** | **Hold-at-20 Heuristic** | Classical Mathematical Rule (Baseline) | **53.10%** | `+0.0620` | `0.00%` *(Reference)* |
| **5** | **Naive Tabular Q** | 3D Tabular Off-Policy TD ($200\text{k}$ ep.) | **38.06%** | `-0.2388` | `-15.04%` |
| **6** | **Random Agent** | Uniform Coin-Flip Baseline | **0.33%** | `-0.9934` | `-52.77%` |

#### Detailed Analysis: What We See in Table 5.1, Why It Happens & What Conclusions Follow

1. **Why does `Hold-at-20` vs. `Hold-at-20` win $53.10\%$ instead of $50.00\%$?**
   * *What we see:* Two identical `Hold-at-20` players do not split wins $50/50$; Player 1 wins **$53.10\%$** of the time (`+0.0620` mean reward).
   * *Why it happens:* Pig is a sequential turn-based game where Player 1 rolls first. Whenever both players need, say, $5$ turns to reach $100$ points, Player 1 completes Turn 5 *before* Player 2 even gets to touch the die in Turn 5!
   * *Conclusion:* A $50\%$ win rate as Player 1 is actually below par; **53.10% is the true baseline to beat**.
2. **How close are our RL agents to the theoretical perfection ceiling of Pig?**
   * *What we see:* **Afterstate Tabular Q** achieves **$57.44\%$** (`+4.34%` above baseline) and **DQN** achieves **$56.03\%$** (`+2.93%` above baseline).
   * *Why it happens & Conclusion:* Because every turn involves fair six-sided dice rolls, even an omniscient dynamic-programming solver ([Neller & Presser, 2004](https://cs.gettysburg.edu/projects/pig/)) achieves a maximum first-player win rate of just under **$58\%$** against a `Hold-at-20` opponent. Winning $57.44\%$ and $56.03\%$ over $10,000$ games means our RL agents have captured **over $90\%$ of the theoretically achievable strategic edge** over the `Hold-at-20` heuristic!
3. **Why does `Afterstate Tabular Q` ($57.44\%$) beat `Naive Tabular Q` ($38.06\%$) by nearly $20$ percentage points?**
   * *What we see:* Both tabular agents played the exact same $200,000$ training episodes, yet Naive Q sits at Rank 5 ($38.06\%$) while Afterstate Q sits at Rank 1 ($57.44\%$).
   * *Why it happens & Conclusion:* Naive Q spreads its $200,000$ episodes across $2,060,602$ 3D cells, leaving most states unlearned. Afterstate Q compresses the problem $200\times$ into $10,201$ 2D post-Hold states and computes the exact $\frac{1}{6}$ dice expectation for `Roll`. **Conclusion: Mathematical domain structure transforms a failing algorithm into an in-distribution champion.**

---

### 5.2 Visual Guide & Deep Interpretation of the 3 Policy Heatmaps (`reports/figures/`)

#### Methodological Prelude: Why Do We Have Exactly 3 Policy Heatmaps for 6 Strategies?
Before inspecting the figures, a natural question arises: *We evaluated 6 strategies—why do we plot policy heatmaps for exactly 3 of them (`Afterstate Tabular Q`, `DQN`, and `PPO`)?* There are four precise methodological reasons:

1. **Strategy 1 (`Random Agent`) — No Stopping Threshold Exists:** A 2D policy heatmap plots, for every scoreboard pair $(s_{\text{agent}}, s_{\text{opp}})$, the **minimum `turn_score` threshold** at which the agent switches from `Roll` to `Hold`. Because the Random Agent flips a $50/50$ coin on every roll regardless of score, it possesses no deterministic threshold—plotting it would produce meaningless visual static.
2. **Strategy 2 (`Hold-at-20 Heuristic`) — Already Embedded Inside All 3 Heatmaps!** Because `Hold-at-20` always holds at $s_{\text{turn}} = 20$ regardless of the opponent's score (except when $s_{\text{agent}} > 80$, where it holds at $100 - s_{\text{agent}}$), a standalone heatmap would just be a uniform, single-color rectangle of value $20$. Instead of wasting a separate figure on a flat block, **`Hold-at-20` is directly plotted inside all three heatmaps as the dashed white reference contour line (`Threshold = 20`)**, allowing immediate visual comparison of where the RL agents play more aggressively or more conservatively than the heuristic!
3. **Strategy 3 (`Naive Tabular Q-Learning`) — No Coherent Threshold Due to the Curse of Dimensionality & Noise:** To plot a clean 2D stopping threshold for a given $(s_{\text{agent}}, s_{\text{opp}})$, an agent's policy along the `turn_score` axis must transition monotonically from `Roll` to `Hold`. Because Naive Q's $2,060,602$ table cells are severely under-visited and corrupted by dice noise ($38.06\%$ win rate), its actions oscillate erratically along a single turn (e.g., choosing `Hold` at $s_{\text{turn}} = 11$, `Roll` at $12$, and `Hold` at $13$), making a well-defined threshold nonexistent.
4. **Strategies 4, 5, and 6 — Direct Visual Comparison of the 3 Winning RL Paradigms:** The three heatmaps spotlight the exact three RL paradigms that defeated the `Hold-at-20` baseline—placing **Domain-Informed Tabular Learning (`Afterstate Q`)**, **Off-Policy Deep RL (`DQN`)**, and **On-Policy Deep RL (`PPO`)** side by side.

> 💡 **Simply Explained (Intuition Box): What is a "Policy Heatmap" and Why Are 3 Strategies Shown?**
> Think of a **Policy Heatmap** as a color-coded "Cheat Sheet" for every possible scoreboard in the game:
> * Look along the bottom axis for **your rival's score** ($0$ to $99$) and along the side axis for **your own score** ($0$ to $99$).
> * The **color** at that spot tells you your **Hold Threshold**: *"How many turn points should I try to roll before I hit Hold?"* Dark/cool colors mean *"Play it safe and stop early ($10$–$15$ points)"*, while bright/warm colors mean *"Go for broke and keep rolling ($30$–$45+$ points)!"*
>
> Why don't we need separate pictures for the other three strategies? Because the **Random Agent** just flips a coin (no cheat sheet), **Naive Q** has a mostly blank, scrambled notebook, and **`Hold-at-20`** is already drawn right on top of all three pictures as a **dashed white line**!

---

#### The Three Policy Heatmaps (`reports/figures/`)

1. **Afterstate Tabular Q-Learning Policy Heatmap:** `reports/figures/tabular_q_policy_heatmap.png`
   ![Afterstate Tabular Q-Learning Policy Heatmap](figures/tabular_q_policy_heatmap.png)
2. **Deep Q-Network (DQN) Policy Heatmap:** `reports/figures/dqn_policy_heatmap.png`
   ![DQN Policy Heatmap](figures/dqn_policy_heatmap.png)
3. **Proximal Policy Optimization (PPO) Policy Heatmap:** `reports/figures/ppo_policy_heatmap.png`
   ![PPO Policy Heatmap](figures/ppo_policy_heatmap.png)

---

#### Region-by-Region Visual Comparison Table: Where to Look, What You See, Why It Happens & Key Insights

| Visual Region on the Heatmaps | Where to Look (Coordinates) | What We Observe Visually | Mathematical Reason (*Why It Looks That Way*) | Strategic & Scientific Insight Derived |
| :--- | :--- | :--- | :--- | :--- |
| **1. Axes & Color Scale** | X-axis: $s_{\text{opp}} \in [0, 99]$<br>Y-axis: $s_{\text{agent}} \in [0, 99]$ | Color encodes the `Hold` threshold $s_{\text{turn}}^*$ from $\le 10$ (dark/cool) to $\ge 40$ (bright/warm). | Represents $\min \{ s_{\text{turn}} \mid \pi(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}}) = \text{Hold} \}$. | Converts black-box Q-tables and neural weights into human-readable risk maps. |
| **2. Dashed White Contour Line** | Diagonal/curved white dashed line across each plot | Marks the exact boundary where the RL agent's threshold equals **$20$** (`Hold-at-20`). | To the right of the line, the agent demands $>20$ points; to the left/above, it banks at $<20$ points. | Proves that $20$ is only optimal along a narrow slice of balanced scores—not across the whole board! |
| **3. "Desperation / Catch-Up Zone"** | **Bottom-Right Corner**<br>($s_{\text{agent}} \in [0, 40]$, $s_{\text{opp}} \in [75, 99]$) | All three heatmaps glow brightly with massive thresholds of **$30$ to $45+$ points**. | When the opponent is one turn away from $100$, passing the die is almost certain defeat. Only a huge turn rally keeps win probability alive. | RL agents autonomously discover *"Hail Mary" endgame aggression* purely from $+1/-1$ terminal rewards. |
| **4. "Safe Lead / Protection Zone"** | **Top-Left Corner**<br>($s_{\text{agent}} \in [65, 85]$, $s_{\text{opp}} \in [0, 35]$) | Colors shift to dark, cautious shades (**$12$ to $16$ points**), well below the `Hold-at-20` line. | With a $50$-point lead, the opponent needs many turns to catch up; banking modest, low-risk points avoids unnecessary busts. | Agents learn *risk aversion when leading*—protecting a big lead rather than gambling greedily. |
| **5. "Goal-Line Strip"** | **Top Horizontal Band**<br>($s_{\text{agent}} \in [80, 99]$, all $s_{\text{opp}}$) | Smooth horizontal bands sloping linearly down toward $1$ at the very top edge ($s_{\text{agent}} = 99$). | Once $s_{\text{turn}} \ge 100 - s_{\text{agent}}$, choosing `Hold` guarantees an immediate $+1.0$ win; rolling further has zero upside. | Confirms all three agents accurately recognize the $100$-point finish line across all opponent scores. |
| **6. Vertical Stripes vs. Smooth Diagonals** | **Full 2D Plane Comparison:**<br>Left (`Afterstate Q`) vs. Middle (`DQN`) & Right (`PPO`) | **Afterstate Q** shows sharp **vertical stripes** around $s_{\text{opp}} \approx 20, 40, 60, 80$ with noisy gaps between them. **DQN & PPO** show smooth, continuous diagonal gradients. | The training opponent (`Hold-at-20`) almost always banks $\approx 20$–$25$ points per turn, landing on clusters near $20, 40, 60, 80$ and rarely visiting $s_{\text{opp}} \in \{12, 33, 55\}$. Tables cannot interpolate between columns; neural networks (`MLP [128, 128]`) smoothly interpolate across $[0, 1]^3$. | **Predictive Diagnostic:** Before running any new test, the vertical stripes warn us that *Afterstate Q* has overfitted to `Hold-at-20`'s exact score footprints, whereas *DQN* and *PPO* learned a true continuous concept of score difference! |

---

### 5.3 Out-of-Distribution (OOD) / Zero-Shot Stress Test (`Hold-at-20` vs. `Hold-at-25`)

The striking visual contrast between the **vertical stripes** of `tabular_q_policy_heatmap.png` and the **smooth diagonal surfaces** of `dqn_policy_heatmap.png` and `ppo_policy_heatmap.png` led us directly to our third research question:
*What happens if we take our trained agents—**without a single step of retraining (Zero-Shot)**—and pit them over $10,000$ episodes against a more aggressive **`Hold-at-25`** opponent?*

Notice why `Hold-at-25` is the ultimate stress test: instead of stopping at multiples of $20$ ($20, 40, 60, 80$), a `Hold-at-25` opponent frequently banks $25$–$30$ points per successful turn, landing on opponent scores around **$25, 50, 75$—precisely inside the unvisited vertical-stripe blind spots of the Afterstate lookup table!**

#### Table 5.3: Zero-Shot Generalization Stress Test ($10,000$ Episodes vs. `Hold-at-25`, `seed=42`)

| Stress-Test Rank | Strategy / Agent | In-Distribution Win Rate (vs. `Hold-at-20`) | Out-of-Distribution Win Rate (vs. `Hold-at-25`) | Absolute Performance Change ($\Delta$) | Rank Shift & Generalization Verdict |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | **DQN (`MLP [128, 128]`)** | 56.03% *(Rank 2)* | **52.37%** | `-3.66%` | **$\uparrow$ Rank 2 $\rightarrow$ Rank 1 (Best Generalist)** |
| **2** | **Hold-at-20 Heuristic** | 53.10% *(Rank 4)* | **51.97%** | `-1.13%` | **$\uparrow$ Rank 4 $\rightarrow$ Rank 2 (Score-Blind Baseline)** |
| **3** | **PPO (`MLP [128, 128]`)** | 53.71% *(Rank 3)* | **51.49%** | `-2.22%` | **$\leftrightarrow$ Stays Rank 3 (Robust Smooth Policy)** |
| **4** | **Afterstate Tabular Q** | **57.44%** *(Rank 1)* | **50.47%** | **`-6.97%`** | **$\downarrow$ Rank 1 $\rightarrow$ Rank 4 (Tabular Overfitting Collapse)** |

#### Detailed Analysis: What We See in Table 5.3, Why It Happens & What It Proves

1. **The Collapse of the Specialist (`Afterstate Tabular Q`: $-6.97\%$ Drop from Rank 1 to Rank 4):**
   * *What we see:* The undisputed champion of Benchmark 1 ($57.44\%$) suffers a massive **$-6.97\%$ drop** down to **$50.47\%$**, falling behind DQN, PPO, and even the simple `Hold-at-20` heuristic!
   * *Why it happens:* During training against `Hold-at-20`, the opponent rarely ended a turn with $s_{\text{opp}} \in [10, 19]$ or $s_{\text{opp}} \in [26, 39]$. When `Hold-at-25` lands on $s_{\text{opp}} = 27$ or $s_{\text{opp}} = 54$, Afterstate Tabular Q queries columns of its 2D table $V(s_{\text{agent}}, s_{\text{opp}})$ that were poorly visited during training, causing it to misjudge the opponent's threat and make suboptimal `Hold`/`Roll` decisions.
2. **The Triumph of the Generalist (`DQN`: $52.37\%$ Claims Rank 1):**
   * *What we see:* **DQN** drops by barely half as much ($-3.66\%$) and **claims #1 overall ($52.37\%$)** against `Hold-at-25`, outperforming both the static `Hold-at-20` baseline ($51.97\%$) and all other RL agents.
   * *Why it happens & Conclusion:* Because DQN's `MLP [128, 128]` processes normalized coordinates $(s_{\text{agent}}/100, s_{\text{opp}}/100, s_{\text{turn}}/100)$ through continuous hyperplane layers, it never memorized isolated integers; instead, it learned a smooth geometric function over the scoreboard. When `Hold-at-25` lands on an unfamiliar score like $s_{\text{opp}} = 27$, DQN seamlessly interpolates between what it learned at $s_{\text{opp}} = 20$ and $s_{\text{opp}} = 40$. **Conclusion: Neural function approximation provides crucial out-of-distribution robustness when the test environment shifts.**

> 💡 **Simply Explained (Intuition Box): Memorizing Exam Questions (`Afterstate Q`) vs. Understanding the Math (`DQN`)**
> Imagine two students studying for a math test by practicing $100$ old homework problems where every question uses multiples of $20$ (like $20 + 20$ or $40 + 20$):
> * **Student A (`Afterstate Tabular Q`)** has a photographic memory and memorizes the exact answer to every homework problem word-for-word. On a test with the exact same homework questions (Benchmark 1 vs. `Hold-at-20`), Student A gets the highest score in the class (**$57.44\%$**)!
> * **Student B (`DQN`)** doesn't memorize exact numbers; instead, they learn the *underlying rule* of how addition works across a smooth number line.
>
> Now comes the surprise final exam (**Benchmark 2 vs. `Hold-at-25`**): the teacher changes the numbers in the questions to multiples of **$25$** ($25, 50, 75$)! Student A panics because those exact numbers aren't in their memorized lookup table— those are the **vertical stripes** in the heatmap!—and drops from 1st place to 4th place (**$-6.97\%$**). Student B (`DQN`) calmly applies the general concept they learned and takes **1st place ($52.37\%$)**! In AI, memorizing exact training data is called **Overfitting**, and succeeding when the teacher changes the numbers is called **Zero-Shot Out-of-Distribution (OOD) Generalization**.

---

### 5.4 Empirical Proof of the "Reward Shaping Trap" (Ablation Study)

In Section 2.2, we argued theoretically that adding dense intermediate rewards to competitive Pig distorts the true win-probability objective. To verify this empirically—and bridge our preliminary single-agent and self-play notebooks (`dicegame_single_agent_V2_20261120.ipynb` and `dicegame_multi_agent_V2_20261120.ipynb`) to the canonical Gymnasium MDP—we conducted a dedicated **Reward Shaping Ablation Study** (`src/envs/shaping_env.py`, `src/agents/train_shaping_q.py`, and Section 8 of `notebooks/pig_rl_complete_study.ipynb`).

A dictionary-based **3D Tabular Q-Learning** agent was trained for $100,000$ episodes ($\alpha = 0.10$, $\gamma = 0.95$, $\varepsilon$: $1.0 \rightarrow 0.01$) against `Hold-at-20` with a seemingly harmless dense banking bonus of **`+0.05`** (`reward_stop = 5 / 100`) on every non-terminal `Hold`, alongside `+1.0` on winning and `-1.0` on losing:

| Strategy / Reward Design | Training Setup | Win Rate vs. `Hold-at-20` (10k Ep.) | Outcome Verdict |
| :--- | :--- | :---: | :--- |
| **Afterstate Tabular Q (Sparse)** | `0.0` step / `+1.0` win / `-1.0` loss ($\gamma = 1.0$) | **57.44%** | Optimal risk-reward alignment |
| **Hold-at-20 Heuristic** | Static mathematical rule-of-thumb | **53.10%** | Mirror baseline reference |
| **Tabular Q (+ Reward Shaping)** | `+0.05` on `Hold` / `+1.0` win / `-1.0` loss ($\gamma = 0.95$) | **0.20%** *(0.25% seeded NB)* | **Severe Reward Hacking / Collapse** |

![Reward Shaping Ablation Study](figures/ablation_study_comparison.png)

#### Why Dense Shaping Causes Behavioral Collapse
Under dense shaping, choosing `Hold` yields an immediate, guaranteed `+0.05` bonus, whereas choosing `Roll` yields `0.0` immediately while exposing accumulated turn points to a $\frac{1}{6}$ bust risk. Combined with temporal discounting ($\gamma = 0.95$), the agent rapidly discovers a **Reward Hacking** loophole: by banking prematurely after tiny gains (or even at $0$ turn points), it harvests safe intermediate bonuses repeatedly while forfeiting the race to $100$ points—losing over **$99.7\%$** of games against `Hold-at-20`. Only **canonical sparse terminal rewards ($\pm 1.0, \gamma = 1.0$)** force the agent to optimize genuine match victory.

> 💡 **Simply Explained (Intuition Box): The "Cobra Effect" of Reward Shaping & Behavioral Collapse**
> In colonial Delhi, the government offered a financial bounty for every dead cobra to eliminate venomous snakes. Instead of hunting wild cobras, enterprising citizens began breeding cobras in captivity to collect the bounty—and when the government cancelled the reward, breeders released them into the streets, resulting in *more* cobras than before! This unintended failure mode is known as the **Cobra Effect**.
>
> In Reinforcement Learning, the exact same trap is called **Reward Hacking**:
> When we gave our agent a tiny, well-meaning bonus of `+0.05` every time it banked points (`Hold`), we thought we were gently teaching it to value safety. But the mathematical optimization engine found a perverse loophole: by banking immediately with $0$ or $2$ points every single turn, it harvested safe `+0.05` bonuses over and over again without ever taking the $16.67\%$ risk of a roll. It became a frantic "point farmer"—completely ignoring the true grand objective of winning the match! The result? It lost **$99.8\%$** of all games ($0.20\%$ win rate).
>
> **The Golden Rule of Reward Engineering:** In competitive zero-sum games, rewards must be tied strictly to the final objective ($+1.0$ Win, $-1.0$ Loss). When you try to micromanage an agent with artificial intermediate rewards, it will optimize your intermediate proxy rather than the real game.

> **End-to-End Reproducibility Note (`src/` CLI Pipeline vs. Standalone Master Notebook vs. Tournament):**  
> All primary benchmark results in Tables 5.1 and 5.3 (`Afterstate Q: 57.44% / 50.47%`, `DQN: 56.03% / 52.37%`, `PPO: 53.71% / 51.49%`, `Hold-at-20: 53.10% / 51.97%`) are reproduced **identically to two decimal places** by the 100% self-contained master notebook (`notebooks/pig_rl_complete_study.ipynb`, `seed=42`). Minor sub-percentage differences appear only on the three auxiliary runs where the standalone notebook enforces explicit seeding (`Random: 0.40% vs. 0.33%`, `Naive Q: 39.18% vs. 38.06%`, `Reward Shaping: 0.25% vs. 0.20%`). Full multi-agent tournament interactions across all six competitors ($150,000$ total games) are executed via `src/utils/tournament.py` and visualized in the standalone showcase notebook `notebooks/pig_rl_round_robin_tournament.ipynb`.

---

### 5.5 Extended Head-to-Head Evaluation: 1v1 Round-Robin Tournament & Bradley-Terry Elo

While single-opponent benchmarks against `Hold-at-20` (Section 5.1) and `Hold-at-25` (Section 5.3) rigorously evaluate agent competence against fixed heuristic standards, real-world competitive play requires evaluating agents directly against one another. In single-opponent testing, an agent might exploit idiosyncrasies of `Hold-at-20` without being a generally dominant competitor.

To eliminate single-opponent bias and establish an unexploitable global ranking, we implemented an exhaustive **1v1 Round-Robin Tournament** (`src/utils/tournament.py`, accompanied by showcase notebook `notebooks/pig_rl_round_robin_tournament.ipynb`). All $6$ representative agents and baselines competed across all $15$ pairwise combinations:

$$\binom{6}{2} = \frac{6 \times 5}{2} = 15 \text{ unique matchups}$$

#### Tournament Engine & Fairness Design
1. **Symmetric First-Player Balancing (50/50):** Pig exhibits a natural first-mover advantage of approximately $\approx 53.5\%$ in balanced play. To ensure absolute game-theoretic fairness, every pair played an extensive sample of $N = 10,000$ games ($150,000$ games total, `seed = 42`), with exactly $5,000$ games started by Agent A and $5,000$ games started by Agent B.
2. **Precomputed Policy Caching:** To evaluate $150,000$ full games in under $40$ seconds on standard CPU hardware, all continuous neural policies (DQN and PPO) and tabular value functions were precomputed into static $101 \times 101 \times 101$ lookup arrays (`int8`), eliminating inference overhead during match simulation.
3. **Bradley-Terry Maximum Likelihood Estimation (MLE) Elo:** Global ratings were computed by fitting the Bradley-Terry logistic model via Newton-Raphson iterations over the empirical pairwise win matrix, anchored at a baseline of $R_{\text{base}} = 1500.0$:

$$P(\text{Player } i \text{ beats Player } j) = \frac{1}{1 + 10^{(R_j - R_i) / 400}}$$

#### Comprehensive Tournament Results ($150,000$ Games, Balanced $50/50$ Starts, `seed = 42`)

| Rank | Competitor / Strategy | Paradigm / Architecture | Elo Rating | Overall Win Rate | Matches Won (Out of 5) | Condorcet Winner? |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | **Afterstate Tabular Q** | 2D Value Table ($101 \times 101$, Sparse) | **1570.1** | **59.21%** | 4 / 5 | No ($47.65\%$ vs. Hold-at-25) |
| **2** | **Hold-at-25 Heuristic** | Static Dynamic Rule ($T = 25$) | **1567.9** | **58.87%** | **5 / 5** | **Yes (Defeats all 5)** |
| **3** | **DQN (Deep Q-Network)** | Stable-Baselines3 (`MLP [128, 128]`) | **1565.8** | **58.54%** | 3 / 5 | No ($47.28\%$ vs. Tab Q, $48.95\%$ vs. H25) |
| **4** | **PPO (Actor-Critic)** | Stable-Baselines3 (`MLP [128, 128]`) | **1552.1** | **56.43%** | 2 / 5 | No ($46.40\%$ vs. Tab Q, $48.44\%$ vs. H25) |
| **5** | **Hold-at-20 Heuristic** | Classical Mathematical Baseline | **1550.6** | **56.19%** | 1 / 5 | No (Defeats only Random: $90.36\%$) |
| **6** | **Random Policy** | Uniform 50/50 (`Roll` / `Hold`) | **1193.5** | **10.75%** | 0 / 5 | No (Floor Baseline) |

#### Full 6x6 Pairwise Win-Rate Matrix (%)
*Note: Cell values indicate the win percentage of the row agent against the column opponent over $10,000$ games ($50/50$ first-player split).*

| Agent (Row) \ Opponent (Col) | Afterstate Q | Hold-at-25 | DQN | PPO | Hold-at-20 | Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Afterstate Tabular Q** | — | 47.65% | 52.72% | 53.60% | 54.23% | 87.87% |
| **Hold-at-25** | 52.35% | — | 51.05% | 51.56% | 50.81% | 88.59% |
| **DQN** | 47.28% | 48.95% | — | 54.20% | 53.17% | 89.10% |
| **PPO** | 46.40% | 48.44% | 45.80% | — | 51.20% | 90.32% |
| **Hold-at-20** | 45.77% | 49.19% | 46.83% | 48.80% | — | 90.36% |
| **Random** | 12.13% | 11.41% | 10.90% | 9.68% | 9.64% | — |

![Pairwise Win-Rate Matrix & Bradley-Terry Elo Rankings](figures/round_robin_heatmap.png)

#### Beginner's Guide & Visual Interpretation: How to Read the Tournament Heatmap
* **Row vs. Column Perspective:** Each cell shows how often the strategy on the left (Row) wins against the strategy along the top (Column). For example, finding `Afterstate Tabular Q` on the left and looking across to `Hold-at-20` shows **`54.23%`**, meaning Afterstate Q won $5,423$ of the $10,000$ games. Looking at the reciprocal cell (`Hold-at-20` row vs. `Afterstate Q` col) shows exactly **`45.77%`** ($54.23\% + 45.77\% = 100.00\%$).
* **Color Gradient (Diverging Palette):** The heatmap utilizes a Seaborn diverging palette (`sns.diverging_palette(220, 20)`) centered at $50.0\%$ (neutral off-white `#f2f1f1`): warm terracotta/coral tones represent winning matchups ($>50\%$, intensifying to `#c3553a` at $100\%$), while cool slate-blue/teal tones represent losing matchups ($<50\%$, deepening to `#3f7f93` at $0\%$).
* **Diagonal Masking:** Agents do not play mirror matches against themselves; the main diagonal is cleanly masked with blank white squares.
* **Axis Labels & Sorting by Elo:** Contenders along both the vertical (Agent / Row) and horizontal (Opponent / Column) axes are ordered strictly by descending Bradley-Terry Elo rank. Each contender's label includes their rounded Elo rating in parentheses (e.g., `Afterstate Tabular Q (1570)`, `Hold-at-25 Heuristic (1568)`, down to `Random Policy (1194)`).
* **Colorbar (Right):** A vertical colorbar on the right maps the continuous win-rate scale from $0.0\%$ to $100.0\%$, anchored at the $50\%$ fair-game threshold.

#### Key Analytical Takeaways & Statistical Insights

1. **Symmetric Balancing Eliminates First-Mover Bias:**
   In Section 5.1, where the evaluated agent always played as Player 1 against `Hold-at-20`, win rates were $57.44\%$ (Afterstate Q), $56.03\%$ (DQN), and $53.71\%$ (PPO). In the tournament, when half of all games are played as Player 2, these head-to-head win rates against `Hold-at-20` adjust to **$54.23\%$** ($-3.21$ pp), **$53.17\%$** ($-2.86$ pp), and **$51.20\%$** ($-2.51$ pp). This $-2.5$ to $-3.2$ percentage-point shift directly reflects Pig's structural first-player advantage ($\approx 53.5\%$ in balanced play), confirming that earlier single-agent benchmarks accurately measured policy strength plus first-player momentum.
2. **Strict Transitivity & Condorcet Winner vs. Elo Winner (Margin-of-Victory Divergence):**
   The tournament results are **strictly transitive** across all contenders: pairwise series wins form a clean, complete ranking without cycles ($5/5 > 4/5 > 3/5 > 2/5 > 1/5 > 0/5$). There is no Rock-Paper-Scissors cycle and no Condorcet paradox (where A beats B, B beats C, but C beats A). Instead, the data reveals an instructive divergence between two distinct evaluation philosophies:
   * **Condorcet Winner (Binary Series Count: "A win is a win"):** Treats each $10,000$-game series as a binary win ($>50\%$) or loss ($<50\%$), irrespective of whether victory was narrow or lopsided. Under this criterion, **`Hold-at-25` is the undisputed Condorcet winner**, defeating all five rivals ($5/5$ series wins: $52.35\%$ vs. Afterstate Q, $51.05\%$ vs. DQN, $51.56\%$ vs. PPO, $50.81\%$ vs. Hold-at-20, and $88.59\%$ vs. Random).
   * **Bradley-Terry Elo Winner (Margin-Weighted Maximum Likelihood: "How decisively do you win?"):** Evaluates all $150,000$ games simultaneously, weighting large victory margins significantly more than razor-thin edges. While `Hold-at-25` edges out the mid-tier field by slim margins ($50.81\%$ vs. `Hold-at-20`, $51.05\%$ vs. `DQN`, $51.56\%$ vs. `PPO`), **`Afterstate Tabular Q` dominates that exact same field decisively** ($54.23\%$ vs. `Hold-at-20`, $52.72\%$ vs. `DQN`, $53.60\%$ vs. `PPO`). These substantial victory margins across the rest of the field comfortably outweigh its single narrow head-to-head loss to `Hold-at-25` ($47.65\%$, caused by tabular overfitting to the `Hold-at-20` training distribution), securing `Afterstate Tabular Q` the #1 rank in both Bradley-Terry Elo ($1570.1$ vs. $1567.9$) and aggregate tournament win rate ($59.21\%$ vs. $58.87\%$).
3. **Statistical Parity in the Elite Tier ($N = 10,000$):**
   At $N = 10,000$ games per matchup, the $95\%$ confidence interval for any win-rate estimate is approximately $\pm 1.96 \sqrt{0.5 \times 0.5 / 10000} \approx \pm 0.98\%$. The top three competitors—`Afterstate Tabular Q` ($59.21\%$), `Hold-at-25` ($58.87\%$), and `DQN` ($58.54\%$)—are separated by a mere **$0.67$ percentage points** across $50,000$ games each. This demonstrates that continuous Deep RL, domain-compressed tabular RL, and optimal threshold heuristics have converged to near-identical competitive strength.
4. **Suboptimal Opponent Exploitation:**
   Interestingly, the more conservative agents (`Hold-at-20`: $90.36\%$, `PPO`: $90.32\%$, `DQN`: $89.10\%$) achieved slightly higher win rates against `Random` than the more aggressive agents (`Hold-at-25`: $88.59\%$, `Afterstate Q`: $87.87\%$). Against an opponent that frequently busts by rolling indefinitely, extreme conservatism is maximally rewarded: simply banking points consistently is sufficient, whereas aggressive roll-pushing introduces unnecessary bust risks.

> 💡 **Simply Explained (Intuition Box): Round-Robin, 50/50 Fairness, Bradley-Terry Elo & Why "Beating Everyone" ≠ #1 Elo**
> **What is a "Round-Robin" Tournament?**
> In a knockout tournament (like the soccer World Cup playoffs), one bad dice roll can eliminate a great champion. In a **Round-Robin tournament**, every player plays against every other player multiple times. It is the fairest possible test of skill because no one can hide behind an easy draw or blame a single streak of bad luck.
>
> **Why do we need 50/50 First-Player Balancing?**
> In Pig, rolling first gives you a head start—the first player wins about $53.5\%$ of games simply because they get the first opportunity to cross $100$ points. If we let our AI always roll first, its score would be inflated by this structural unfairness. By forcing exactly half the games ($5,000$) to start as Player 1 and half ($5,000$) as Player 2, the advantage cancels out completely ($50/50$), isolating the pure intelligence of each strategy.
>
> **What is the Bradley-Terry Elo Model?**
> Developed originally for chess, an **Elo rating** measures relative skill. If Player A has a higher Elo than Player B, the Bradley-Terry formula calculates the exact mathematical probability that A should beat B. By fitting this model to all $150,000$ game results simultaneously, we get a single, robust skill number for each agent that accounts for the strength of their opponents.
>
> **What is "Strict Transitivity" and Why Is "Beating Everyone" ≠ #1 Elo?**
> In games like Rock-Paper-Scissors, there is a cycle where Rock beats Scissors, Scissors beats Paper, and Paper beats Rock. Our tournament has **no cycles at all**—it is **strictly transitive**: Rank 1 beats Rank 2, Rank 2 beats Rank 3, and so on, forming a clean ladder:
> $$\text{Hold-at-25 } (5/5) > \text{Afterstate Q } (4/5) > \text{DQN } (3/5) > \text{PPO } (2/5) > \text{Hold-at-20 } (1/5) > \text{Random } (0/5)$$
>
> Why, then, does `Afterstate Tabular Q` win the #1 Elo trophy if `Hold-at-25` won all $5/5$ direct duels?
> Think of a soccer league:
> - **Team A (`Hold-at-25`):** Wins every single match against every team in the league, but each game is a gritty **1–0** victory (*Undefeated Head-to-Head King* = **Condorcet Winner**).
> - **Team B (`Afterstate Q`):** Narrowly loses the direct clash against Team A (**0–1**), but blows away every other team in the league with commanding **4–0** and **5–0** victories (*Dominant Goal Difference & Field Rating* = **Elo Winner**).
>
> **The Bottom Line:** Condorcet asks *"Who wins each individual duel?"* (counting each series as a binary checkmark), whereas Bradley-Terry Elo asks *"Who dominates across the entire league most decisively?"* (weighting every single victory margin). Both perspectives are mathematically sound and together give the complete picture of competitive power.

---

## 6. Diagnostic Synthesis: What Worked, What Hit Limits & Why

### 6.1 What Worked Exceptionally Well — and Why?

1. **Afterstate State-Space Compression ($200\times$ Reduction):**
   * *Why it worked:* By recognizing that `Hold` deterministically maps any 3D state $(s_{\text{agent}}, s_{\text{opp}}, s_{\text{turn}})$ to a 2D post-decision state $(s_{\text{agent}} + s_{\text{turn}}, s_{\text{opp}})$, we shrank the tabular state space from $2,060,602$ Q-values down to $10,201$ state values. That $200\times$ sample-efficiency boost transformed tabular learning from a $38.06\%$ failure into a $57.44\%$ in-distribution winner.
2. **Sparse Terminal Rewards ($\pm 1.0$) with Undiscounted Returns ($\gamma = 1.0$):**
   * *Why it worked:* Avoiding intermediate point-based reward shaping prevented the agents from becoming timid "point farmers." Because $\gamma = 1.0$ equates expected return directly with $2 \cdot P(\text{Win}) - 1$, all three successful RL agents spontaneously discovered score-aware risk management—playing cautiously when ahead and launching $35+$-point rallies when facing imminent defeat.
3. **Off-Policy Experience Replay in DQN (`buffer_size = 100,000`):**
   * *Why it worked:* In a dice game where a $\frac{1}{6}$ bust rate injects massive statistical noise into every trajectory, sampling randomized mini-batches of $256$ transitions from a $100,000$-step buffer decoupled neural weight updates from short-term lucky or unlucky streaks, enabling DQN to outperform PPO in both benchmarks ($56.03\%$ and $52.37\%$).
4. **Policy Heatmaps as Explainable AI (XAI) Diagnostics:**
   * *Why it worked:* Looking only at Benchmark 1 win rates ($57.44\%$) would have lulled us into deploying Afterstate Tabular Q blindly. Plotting the 2D stopping thresholds immediately exposed the vertical-stripe blind spots caused by single-opponent training—predicting the exact outcome of the `Hold-at-25` stress test before a single test game was rolled.
5. **Symmetric Round-Robin Validation & Policy Precomputation:**
   * *Why it worked:* Precomputing continuous neural network policies and tabular value functions into static $101 \times 101 \times 101$ lookup arrays enabled high-throughput simulation of $150,000$ games across $15$ distinct matchups in under $40$ seconds. Enforcing an exact $50/50$ first-player split neutralized Pig's structural $\approx 53.5\%$ first-mover advantage, revealing that top-tier Tabular Q, Hold-at-25, and DQN operate in statistical parity within a $0.67$ percentage-point window.

### 6.2 What Problems, Limitations & Boundaries Did We Encounter — and Why?

1. **Sample Inefficiency & The Curse of Dimensionality in Naive 3D Q-Learning ($38.06\%$):**
   * *Why we hit this limit:* A lookup table with $2,060,602$ independent cells cannot share statistical strength between adjacent states. Under high dice variance, $200,000$ episodes leave the vast majority of the 3D state space unvisited or dominated by single-roll noise.
2. **Tabular Overfitting to Opponent Score Clusters ($-6.97\%$ Collapse vs. `Hold-at-25`):**
   * *Why we hit this limit:* Because a discrete table has zero spatial continuity ($V(s_1, 20)$ and $V(s_1, 25)$ are unrelated memory addresses), training against a single fixed opponent (`Hold-at-20`) leaves "swiss-cheese" vertical gaps across unvisited opponent scores.
3. **High On-Policy Monte-Carlo / GAE Variance in PPO ($53.71\%$ vs. DQN's $56.03\%$):**
   * *Why we hit this limit:* On-policy algorithms must discard past data after each policy update (`n_steps = 2048`). In a game dominated by pure dice luck, small on-policy rollout windows experience high return variance, forcing PPO's clipped objective to take more conservative steps than off-policy value iteration.
4. **Single-Opponent Training Bias (Absence of Self-Play):**
   * *Why we hit this limit:* Training solely against `Hold-at-20` taught our agents how to maximally *exploit* `Hold-at-20` rather than converging to an unexploitable game-theoretic Nash equilibrium across all possible opponent styles.
5. **Opponent-Specific Vulnerability & Margin-of-Victory Divergence (Condorcet vs. Elo):**
   * *Why we hit this limit:* Pairwise tournament series are strictly transitive ($5/5 > 4/5 > 3/5 > 2/5 > 1/5 > 0/5$), with `Hold-at-25` defeating all five opponents as the undisputed Condorcet winner. However, because `Afterstate Tabular Q` was trained exclusively against `Hold-at-20`, it developed a specific tabular vulnerability against the more aggressive `Hold-at-25` ($47.65\%$). Despite this head-to-head loss, `Afterstate Tabular Q` claimed #1 in global Bradley-Terry Elo ($1570.1$) because its victory margins against DQN ($52.72\%$), PPO ($53.60\%$), and Hold-at-20 ($54.23\%$) were substantially wider than `Hold-at-25`'s narrower victories ($50.81\%$ to $51.56\%$).

---

## 7. Lessons Learned, Future Outlook & Final Conclusion

### 7.1 Five Actionable Lessons Learned for RL Practitioners

1. **The Specialist vs. Generalist Trade-Off:**
   If your deployment environment is $100\%$ stationary, closed, and known in advance, **domain-engineered tabular RL (`Afterstate Q`, $57.44\%$)** is faster to train, mathematically transparent, and achieves the highest peak precision. However, if real-world opponents or environment dynamics can shift after deployment, **Deep RL (`DQN`, $52.37\%$ #1 OOD)** is far superior due to continuous spatial interpolation.
2. **Mathematical Domain Structure Beats Raw Compute:**
   Before scaling up hardware or training for millions of extra episodes, inspect the MDP transition physics. Compressing a 3D state-action space into a 2D afterstate space improved performance by $+19.38$ percentage points at zero additional compute cost.
3. **Prefer Off-Policy Replay Buffers in High-Noise Discrete Games:**
   When environment transitions are heavily corrupted by aleatoric randomness (dice rolls, card draws, noisy sensors) and the action space is small and discrete, **Off-Policy DQN** extracts cleaner value gradients than On-Policy Actor-Critic methods like PPO.
4. **Never Trust a Single Scalar Metric Without Visual Policy Diagnostics:**
   In-distribution win rate alone hides structural fragility. Visualizing learned policies across the state space (via threshold heatmaps) is essential to detect unvisited state-space pockets and overfitting prior to real-world deployment.
5. **Symmetric Head-to-Head Tournament Evaluation Disentangles Binary Wins from Global Elo Dominance:**
   Evaluating against a single static benchmark masks first-mover biases and opponent-specific blind spots. An exhaustive round-robin tournament with balanced $50/50$ player order, precomputed policy arrays, and Bradley-Terry Elo estimation provides the only reliable ground-truth measure of competitive performance—revealing both the undefeated direct-duel champion (`Hold-at-25`, $5/5$ Condorcet winner) and the margin-weighted global powerhouse (`Afterstate Tabular Q`, Elo $1570.1$).

### 7.2 Future Outlook: Toward Game-Theoretic Nash Equilibrium via Self-Play

Our findings point directly to two exciting extensions for future research:
* **Curriculum & League Training:** Training both `Afterstate Tabular Q` and `DQN` against a randomized pool of opponents (`Hold-at-15`, `Hold-at-20`, `Hold-at-25`, `Hold-at-30`, plus random exploratory opponents) would force the opponent score $s_{\text{opp}}$ to visit every integer column from $0$ to $99$ uniformly—erasing the vertical stripes in the tabular heatmap!
* **Iterative Self-Play / Fictitious Play:** By pitting the learning agent against historical checkpoints of itself, the policy would move beyond exploiting a static heuristic and converge toward the true game-theoretic **Nash Equilibrium** of Pig (where optimal first-player win probability against an optimal opponent sits at approximately $53.0\%$, as established via dynamic programming by [Neller & Presser, 2004](https://cs.gettysburg.edu/projects/pig/)).

### 7.3 Final Conclusion

The dice game "Pig" deceptively masks a profound problem in stochastic control behind a single six-sided die and a $100$-point finish line. Through this end-to-end study, we demonstrated that Reinforcement Learning agents trained purely on sparse terminal win/loss signals ($\pm 1.0, \gamma = 1.0$) can successfully overcome severe dice noise, outperform classical mathematical heuristics, and learn intuitive, human-interpretable risk management—pushing hard when trailing and protecting leads when ahead.

Most importantly, comparing **Afterstate Tabular Q-Learning**, **DQN**, and **PPO** across in-distribution benchmarks, zero-shot stress tests, and an exhaustive $150,000$-game Round-Robin tournament illuminated one of the deepest principles of modern artificial intelligence: **domain-informed tables master the exact world they have seen ($57.44\%$, Elo $1570.1$), but neural networks master the unseen world between the lines ($52.37\%$, Elo $1565.8$), converging to near statistical parity with optimal dynamic heuristics.**

---

## 8. Verified References & Further Reading

1. **Neller, T. W., & Presser, C. G. (2004).** *Optimal Play of the Dice Game Pig.* The UMAP Journal, 25(1), 25–47.  
   Official Project & Paper Link: [https://cs.gettysburg.edu/projects/pig/](https://cs.gettysburg.edu/projects/pig/)
2. **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press, Cambridge, MA. (Specifically Chapter 3: *Finite Markov Decision Processes* & Chapter 6: *Temporal-Difference Learning and Afterstates*).  
   Official Full-Text Link: [http://incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html)
3. **Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., ... & Hassabis, D. (2015).** *Human-level control through deep reinforcement learning.* Nature, 518(7540), 529–533.  
   DOI Link: [https://doi.org/10.1038/nature14236](https://doi.org/10.1038/nature14236)
4. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** *Proximal Policy Optimization Algorithms.* arXiv preprint arXiv:1707.06347.  
   arXiv Link: [https://arxiv.org/abs/1707.06347](https://arxiv.org/abs/1707.06347)
5. **Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., ... & Younis, O. G. (2024).** *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* arXiv preprint arXiv:2407.17032.  
   Official Documentation Link: [https://gymnasium.farama.org/](https://gymnasium.farama.org/)
6. **Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021).** *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* Journal of Machine Learning Research (JMLR), 22(268), 1–8.  
   JMLR Paper Link: [https://jmlr.org/papers/v22/20-1364.html](https://jmlr.org/papers/v22/20-1364.html)

---

## 9. Appendix: Glossary & Abbreviations

### A. Key Reinforcement Learning, Evaluation & Game-Theory Concepts

| Concept / Term | Formal Definition & Intuitive Meaning in This Project |
| :--- | :--- |
| **Ablation Study** | An experimental procedure where individual components of an algorithmic pipeline (e.g., intermediate reward bonuses vs. purely sparse terminal rewards) are systematically isolated, removed, or varied to measure their exact causal contribution to overall system behavior. |
| **Actor-Critic Architecture** | A hybrid Reinforcement Learning framework combining policy-based and value-based learning. The **Actor** ($\pi_\theta$) selects actions in pursuit of reward, while the **Critic** ($V_\phi$) estimates the expected return of the current state, guiding the Actor's policy updates with reduced variance. |
| **Afterstate Value Learning** | A model-informed Temporal-Difference method (Sutton & Barto, 2018) where value functions are defined over the deterministic intermediate state immediately following an action, before environment stochasticity occurs. In Pig, evaluating the state after `Hold` compresses the state space from 3D ($2.06\text{M}$ states) to 2D ($10,201$ states). |
| **Bradley-Terry Model (MLE Elo)** | A probabilistic model for predicting pairwise outcomes among competing entities: $P(i \succ j) = \frac{1}{1 + 10^{(R_j - R_i) / 400}}$. Fitting this model via Maximum Likelihood Estimation across a 1v1 tournament yields robust global Elo ratings anchored at a reference baseline ($R_{\text{base}} = 1500$). |
| **Condorcet Winner** | A game-theoretic candidate who wins every single pairwise head-to-head series against all other competitors in an exhaustive round-robin tournament. In our $150,000$-game tournament, `Hold-at-25` is the empirical Condorcet winner ($5/5$ series wins). Even under strict transitivity (where results form a complete ranking without cycles), the Condorcet winner can diverge from the Bradley-Terry Elo winner if another competitor achieves substantially wider victory margins against the rest of the field. |
| **Curse of Dimensionality** | The exponential growth of state-space volume as additional state dimensions are introduced. In naive 3D tabular Q-learning, the resulting $2.06\text{M}$ state-action table remains sparsely visited even after $200,000$ training episodes, causing learning failure ($38.06\%$ win rate). |
| **Deep Q-Network (DQN)** | An off-policy Reinforcement Learning algorithm that approximates state-action values $Q(s, a; \theta)$ using deep neural networks, stabilized through an Experience Replay Buffer and a periodically updated Target Network (Mnih et al., 2015). |
| **Experience Replay Buffer** | A fixed-capacity FIFO memory buffer storing past transition tuples $(s_t, a_t, r_t, s_{t+1}, d_t)$. Uniform mini-batch sampling breaks temporal correlations between consecutive steps, stabilizing gradient descent in Deep RL. |
| **Markov Decision Process (MDP)** | A formal mathematical framework for sequential decision-making under uncertainty, defined by the 5-tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$. The Markov property requires that future transitions depend solely on the current state and action, not historical trajectories. |
| **Policy Heatmap** | An Explainable AI (XAI) diagnostic visualization mapping an agent's decision boundary (the minimum `turn_score` required before choosing `Hold`) across all combinations of `agent_score` and `opponent_score`. |
| **Proximal Policy Optimization (PPO)** | An on-policy actor-critic algorithm that maximizes a surrogate objective with a clipped probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$, preventing destabilizingly large policy updates while maintaining sample efficiency (Schulman et al., 2017). |
| **Reward Hacking / Shaping Trap** | An unintended failure mode where an agent maximizes artificial intermediate proxy rewards (e.g., banking bonuses) rather than the true objective (winning the match), leading to behavioral collapse and near-zero win rates ($0.20\%$). |

### B. Abbreviations & Technical Notation

| Abbreviation / Symbol | Full Meaning & Project Context |
| :--- | :--- |
| **CI** | **Confidence Interval** — Statistical margin of error; for $N = 10,000$ games, the $95\%$ CI is $\pm 0.98\%$. |
| **CLI** | **Command-Line Interface** — Terminal execution pipeline via `python -m src...`. |
| **DL** | **Deep Learning** — Neural network function approximation with backpropagation and gradient descent. |
| **DPI** | **Dots Per Inch** — Publication-grade figure rendering resolution ($300\text{ DPI}$). |
| **DQN** | **Deep Q-Network** — Off-policy value-based deep reinforcement learning algorithm. |
| **Elo / ELO** | **Elo Rating System** — Global comparative skill metric derived via the Bradley-Terry logistic model ($R_{\text{base}} = 1500$). |
| **FC** | **Fully Connected** — Dense neural network layer connecting all input neurons to all output neurons. |
| **MDP** | **Markov Decision Process** — Formal 5-tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$ modeling the game of Pig. |
| **MLP** | **Multi-Layer Perceptron** — Feedforward artificial neural network architecture (e.g., `[128, 128]`). |
| **MSE** | **Mean Squared Error** — Loss function $\mathcal{L}(\theta) = \mathbb{E}[(Q(s, a; \theta) - y)^2]$ minimized during DQN training. |
| **OOD** | **Out-of-Distribution** — Zero-shot testing against unseen opponents or distributions (e.g., `Hold-at-25`). |
| **PPO** | **Proximal Policy Optimization** — On-policy actor-critic algorithm utilizing clipped surrogate objectives. |
| **RL** | **Reinforcement Learning** — Goal-directed learning through trial-and-error interaction with an environment. |
| **SB3** | **Stable-Baselines3** — Reliable PyTorch implementation library for RL algorithms (Raffin et al., 2021). |
| **TD** | **Temporal Difference** — Bootstrapped learning method updating value estimates from subsequent value estimates. |
| **XAI** | **Explainable Artificial Intelligence** — Diagnostic techniques (such as policy heatmaps) that interpret learned policies. |
