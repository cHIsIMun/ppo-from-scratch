"""Train full PPO on LunarLander-v3.

Note: reduced budget (150k steps) for CPU feasibility.

Run: uv run python experiments/run_lunarlander.py
Saves: results/ppo_lunarlander.png
"""
from __future__ import annotations
import gymnasium as gym
from ppo.ppo import PPO
from ppo.rollout_buffer import RolloutBuffer
from ppo.trainer import PPOTrainer
from ppo.utils.plotting import plot_learning_curves

SEED = 0
TOTAL_STEPS = 150_000
ROLLOUT = 2048


def main():
    env = gym.make("LunarLander-v3")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = PPO(obs_dim, n_actions, lr=3e-4, clip_eps=0.2, epochs=10,
                minibatch_size=64, entropy_coef=0.01)
    buf = RolloutBuffer(size=ROLLOUT, obs_dim=obs_dim, gamma=0.99, gae_lambda=0.95, use_gae=True)
    trainer = PPOTrainer(agent, env, buf, seed=SEED)
    history = trainer.train(total_steps=TOTAL_STEPS, rollout_len=ROLLOUT)
    mean = trainer.evaluate(num_episodes=10)
    print(f"PPO LunarLander: eval mean return = {mean:.1f}")
    plot_learning_curves({"PPO": history}, out_path="results/ppo_lunarlander.png",
                         window=20, title="PPO — LunarLander-v3 (150k steps)")
    print("saved results/ppo_lunarlander.png")


if __name__ == "__main__":
    main()
