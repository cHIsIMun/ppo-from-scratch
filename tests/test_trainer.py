import gymnasium as gym
from ppo.ppo import PPO
from ppo.rollout_buffer import RolloutBuffer
from ppo.trainer import PPOTrainer


def test_trainer_trains_and_returns_history():
    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = PPO(obs_dim, n_actions, epochs=2, minibatch_size=32)
    buf = RolloutBuffer(size=128, obs_dim=obs_dim, gamma=0.99, gae_lambda=0.95, use_gae=True)
    trainer = PPOTrainer(agent, env, buf, seed=0)
    history = trainer.train(total_steps=256, rollout_len=128)
    assert len(history.returns) >= 1
    assert all(isinstance(r, float) for r in history.returns)


def test_trainer_evaluate_returns_float():
    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = PPO(obs_dim, n_actions, epochs=1, minibatch_size=32)
    buf = RolloutBuffer(size=64, obs_dim=obs_dim)
    trainer = PPOTrainer(agent, env, buf, seed=0)
    mean = trainer.evaluate(num_episodes=2)
    assert isinstance(mean, float)
