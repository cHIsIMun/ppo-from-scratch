"""Ablation study on LunarLander-v3: remove GAE / clipping / entropy one at a time.

Note: reduced budget (2 seeds, 150k steps each) for CPU feasibility.

Run: uv run python experiments/run_ablation.py
Saves: results/ablation.png and results/ablation_table.md
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from ppo.ppo import PPO
from ppo.rollout_buffer import RolloutBuffer
from ppo.trainer import PPOTrainer
from ppo.utils.plotting import plot_learning_curves

TOTAL_STEPS = 150_000
ROLLOUT = 2048
SEEDS = [0, 1]

VARIANTS = {
    "full":       dict(use_gae=True,  use_clipping=True,  use_entropy=True),
    "no-GAE":     dict(use_gae=False, use_clipping=True,  use_entropy=True),
    "no-clip":    dict(use_gae=True,  use_clipping=False, use_entropy=True),
    "no-entropy": dict(use_gae=True,  use_clipping=True,  use_entropy=False),
}


def run_variant(name, cfg):
    histories, finals = [], []
    for seed in SEEDS:
        env = gym.make("LunarLander-v3")
        obs_dim = env.observation_space.shape[0]
        n_actions = env.action_space.n
        agent = PPO(obs_dim, n_actions, lr=3e-4, clip_eps=0.2, epochs=10, minibatch_size=64,
                    use_clipping=cfg["use_clipping"], use_entropy=cfg["use_entropy"])
        buf = RolloutBuffer(size=ROLLOUT, obs_dim=obs_dim, gamma=0.99, gae_lambda=0.95,
                            use_gae=cfg["use_gae"])
        trainer = PPOTrainer(agent, env, buf, seed=seed)
        hist = trainer.train(total_steps=TOTAL_STEPS, rollout_len=ROLLOUT)
        histories.append(hist)
        finals.append(trainer.evaluate(num_episodes=10))
    print(f"{name}: eval finals over seeds {SEEDS} = {finals}")
    return histories[0], float(np.mean(finals)), float(np.std(finals))


def main():
    curves, rows = {}, []
    for name, cfg in VARIANTS.items():
        hist, mean, std = run_variant(name, cfg)
        curves[name] = hist
        rows.append((name, mean, std))
    plot_learning_curves(curves, out_path="results/ablation.png", window=20,
                         title="PPO ablation — LunarLander-v3 (150k steps, 2 seeds)")
    lines = ["# PPO Ablation - LunarLander-v3",
             "",
             "Reduced budget: 150k steps per run, seeds [0, 1].",
             "",
             "| Variant | Eval return (mean +/- std over seeds 0,1) |",
             "|---------|---------------------------------------------|"]
    for name, mean, std in rows:
        lines.append(f"| {name} | {mean:.1f} +/- {std:.1f} |")
    with open("results/ablation_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved results/ablation.png and results/ablation_table.md")


if __name__ == "__main__":
    main()
