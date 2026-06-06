import numpy as np
from ppo.rollout_buffer import RolloutBuffer


def test_gae_matches_manual_two_steps():
    buf = RolloutBuffer(size=2, obs_dim=1, gamma=1.0, gae_lambda=1.0, use_gae=True)
    buf.add(obs=[0.0], action=0, log_prob=0.0, reward=1.0, done=False, value=0.5)
    buf.add(obs=[0.0], action=1, log_prob=0.0, reward=2.0, done=True, value=0.7)
    buf.compute_returns_and_advantages(last_value=0.0)
    assert np.allclose(buf.advantages, [2.5, 1.3])
    assert np.allclose(buf.returns, [3.0, 2.0])


def test_no_gae_uses_mc_return_minus_value():
    buf = RolloutBuffer(size=2, obs_dim=1, gamma=1.0, gae_lambda=0.95, use_gae=False)
    buf.add(obs=[0.0], action=0, log_prob=0.0, reward=1.0, done=False, value=0.5)
    buf.add(obs=[0.0], action=1, log_prob=0.0, reward=2.0, done=True, value=0.7)
    buf.compute_returns_and_advantages(last_value=0.0)
    assert np.allclose(buf.returns, [3.0, 2.0])
    assert np.allclose(buf.advantages, [2.5, 1.3])


def test_minibatches_cover_all_data_once():
    buf = RolloutBuffer(size=4, obs_dim=2, gamma=0.99, gae_lambda=0.95, use_gae=True)
    for i in range(4):
        buf.add(obs=[float(i), 0.0], action=i % 2, log_prob=-0.1,
                reward=1.0, done=(i == 3), value=0.0)
    buf.compute_returns_and_advantages(last_value=0.0)
    seen = 0
    for mb in buf.get_minibatches(batch_size=2):
        obs, actions, old_log_probs, advantages, returns = mb
        seen += len(actions)
    assert seen == 4
