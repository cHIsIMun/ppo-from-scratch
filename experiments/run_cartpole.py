"""Train PPO on CartPole-v1 to validate the implementation.

Run: uv run python experiments/run_cartpole.py
Saves: results/ppo_cartpole.png
"""
from __future__ import annotations
import gymnasium as gym
from ppo.ppo import PPO
from ppo.rollout_buffer import RolloutBuffer
from ppo.trainer import PPOTrainer
from ppo.utils.plotting import plot_learning_curves

SEED = 0


def main():
    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = PPO(obs_dim, n_actions, lr=3e-4, clip_eps=0.2, epochs=10, minibatch_size=64)
    buf = RolloutBuffer(size=2048, obs_dim=obs_dim, gamma=0.99, gae_lambda=0.95, use_gae=True)
    trainer = PPOTrainer(agent, env, buf, seed=SEED)
    history = trainer.train(total_steps=100_000, rollout_len=2048)
    mean = trainer.evaluate(num_episodes=10)
    print(f"PPO CartPole: eval mean return = {mean:.1f}")
    plot_learning_curves({"PPO": history}, out_path="results/ppo_cartpole.png",
                         window=10, title="PPO — CartPole-v1")
    print("saved results/ppo_cartpole.png")


if __name__ == "__main__":
    main()
