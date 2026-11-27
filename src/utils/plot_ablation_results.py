import os
import matplotlib.pyplot as plt
import pandas as pd

# 1. Gesamtdaten aller evaluierten Strategien gegen Hold-at-20
data = [
    {"Strategie": "Afterstate Tabular Q", "Paradigma": "2D Tabular TD (Sparse)", "Siegquote (%)": 57.44},
    {"Strategie": "DQN (MLP [128,128])", "Paradigma": "Deep RL (Sparse)", "Siegquote (%)": 56.03},
    {"Strategie": "PPO (MLP [128,128])", "Paradigma": "Deep RL (Sparse)", "Siegquote (%)": 53.71},
    {"Strategie": "Hold-at-20 Heuristik", "Paradigma": "Statische Baseline", "Siegquote (%)": 53.10},
    {"Strategie": "Naives Tabular Q", "Paradigma": "3D Tabular TD (Sparse)", "Siegquote (%)": 38.06},
    {"Strategie": "Tabular Q + Reward Shaping", "Paradigma": "Tabular TD (Shaping)", "Siegquote (%)": 0.20}
]

df_final = pd.DataFrame(data).sort_values(by="Siegquote (%)", ascending=False)
print("=== GESAMTÜBERSICHT ALLER STRATEGIEN ===")
print(df_final.to_string(index=False))

# 2. Grafik generieren
strategies = [
    "Afterstate Q\n(Sparse Rewards)",
    "Hold-at-20\n(Baseline)",
    "Tabular Q\n(+ Reward Shaping)"
]
win_rates = [57.44, 53.10, 0.20]
colors = ["#2ca02c", "#1f77b4", "#d62728"]

plt.figure(figsize=(9, 5))
bars = plt.bar(strategies, win_rates, color=colors, width=0.5)

plt.ylabel("Siegquote gegen Hold-at-20 (%)", fontsize=11)
plt.title("Ablationstest: Sparse Rewards vs. Reward Shaping im Multiplayer-Pig", fontsize=12, fontweight='bold')
plt.ylim(0, 65)
plt.axhline(53.10, color="gray", linestyle="--", alpha=0.7, label="Hold-at-20 Spiegel-Baseline")

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold')

plt.legend()
plt.grid(axis='y', linestyle=':', alpha=0.7)
plt.tight_layout()

# Absoluten Pfad zum Projekt-Root ermitteln (zwei Ebenen hoch von src/utils/)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
output_dir = os.path.join(project_root, "reports", "figures")
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "ablation_study_comparison.png")
plt.savefig(output_path, dpi=300)
print(f"\nGrafik erfolgreich unter '{output_path}' gespeichert!")

plt.show()