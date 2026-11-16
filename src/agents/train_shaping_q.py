import random
import numpy as np
from src.envs.shaping_env import MultiplayerPigEnvWithShaping


def train_shaping_agent(episodes=100000):
    env = MultiplayerPigEnvWithShaping(target_score=100, reward_stop=5)
    Q_shaping = {}

    alpha = 0.1
    gamma = 0.95
    epsilon = 1.0

    def get_q(state):
        if state not in Q_shaping:
            Q_shaping[state] = {"HOLD": 0.0, "ROLL": 0.0}
        return Q_shaping[state]

    for ep in range(episodes):
        state = env.reset()
        done = False

        # Epsilon-Decay
        epsilon = max(0.01, epsilon * 0.9999)

        while not done:
            q_vals = get_q(state)
            # Epsilon-Greedy Aktionenwahl
            if random.random() < epsilon:
                action = random.choice(["HOLD", "ROLL"])
            else:
                action = max(q_vals, key=q_vals.get)

            next_state, reward, done = env.step(action)
            next_q = get_q(next_state)

            # Q-Learning Update
            old_q = q_vals[action]
            max_next_q = 0.0 if done else max(next_q.values())

            new_q = old_q + alpha * (reward + gamma * max_next_q - old_q)
            q_vals[action] = new_q

            state = next_state

    return Q_shaping


def evaluate_shaping_agent(Q_table, test_episodes=10000):
    env = MultiplayerPigEnvWithShaping(target_score=100, reward_stop=5)
    wins = 0
    total_rewards = []

    for _ in range(test_episodes):
        state = env.reset()
        done = False
        ep_reward = 0

        while not done:
            if state in Q_table:
                action = max(Q_table[state], key=Q_table[state].get)
            else:
                action = "ROLL"

            next_state, reward, done = env.step(action)
            ep_reward += reward
            state = next_state

        if env.agent_score >= env.target_score:
            wins += 1
        total_rewards.append(ep_reward)

    win_rate = (wins / test_episodes) * 100
    mean_reward = sum(total_rewards) / test_episodes
    return win_rate, mean_reward


if __name__ == "__main__":
    print("Trainiere Reward-Shaping-Agenten...")
    trained_q_shaping = train_shaping_agent(100000)
    print("Training abgeschlossen!")

    print("Starte Evaluation gegen Hold-at-20...")
    shaping_win_rate, shaping_mean_reward = evaluate_shaping_agent(trained_q_shaping, test_episodes=10000)
    print(
        f"Ergebnis Reward-Shaping-Agent: Siegquote = {shaping_win_rate:.2f}%, Mean Reward = {shaping_mean_reward:.4f}")