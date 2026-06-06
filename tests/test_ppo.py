import numpy as np
import torch
from ppo.ppo import PPO, clipped_surrogate
from ppo.rollout_buffer import RolloutBuffer


def test_clipped_surrogate_clips_high_ratio():
    adv = torch.tensor([1.0])
    old_logp = torch.tensor([0.0])
    new_logp = torch.tensor([1.0])  # ratio = e^1 ~ 2.718, eps=0.2 -> clip to 1.2
    loss_clipped = clipped_surrogate(new_logp, old_logp, adv, clip_eps=0.2, use_clipping=True)
    loss_unclipped = clipped_surrogate(new_logp, old_logp, adv, clip_eps=0.2, use_clipping=False)
    assert torch.isclose(loss_clipped, torch.tensor(-1.2), atol=1e-4)
    assert loss_unclipped < loss_clipped


def test_clipped_surrogate_negative_advantage():
    import torch
    from ppo.ppo import clipped_surrogate
    # ratio baixo (new < old) com vantagem negativa: o clip protege o lado inferior
    adv = torch.tensor([-1.0])
    old_logp = torch.tensor([0.0])
    new_logp = torch.tensor([-1.0])  # ratio = e^-1 ~ 0.368; clip inferior = 1-0.2 = 0.8
    loss_clipped = clipped_surrogate(new_logp, old_logp, adv, clip_eps=0.2, use_clipping=True)
    loss_unclipped = clipped_surrogate(new_logp, old_logp, adv, clip_eps=0.2, use_clipping=False)
    # objetivo = min(ratio*adv, clip*adv); com adv<0, min escolhe o mais negativo.
    # ratio*adv = 0.368*(-1) = -0.368 ; clip*adv = 0.8*(-1) = -0.8 ; min = -0.8
    # loss = -min = 0.8
    assert torch.isclose(loss_clipped, torch.tensor(0.8), atol=1e-4)
    # unclipped: -(ratio*adv) = -(-0.368) = 0.368
    assert torch.isclose(loss_unclipped, torch.tensor(0.368), atol=1e-3)


def test_act_returns_valid_action():
    agent = PPO(obs_dim=4, n_actions=2)
    a, logp, v = agent.act(np.zeros(4, dtype=np.float32))
    assert int(a) in (0, 1)


def test_update_runs_and_returns_metrics():
    agent = PPO(obs_dim=2, n_actions=2, epochs=2, minibatch_size=2)
    buf = RolloutBuffer(size=4, obs_dim=2, gamma=0.99, gae_lambda=0.95, use_gae=True)
    rng = np.random.default_rng(0)
    for i in range(4):
        s = rng.standard_normal(2).astype(np.float32)
        a, logp, v = agent.act(s)
        buf.add(obs=s, action=int(a), log_prob=float(logp), reward=1.0,
                done=(i == 3), value=float(v))
    buf.compute_returns_and_advantages(last_value=0.0)
    metrics = agent.update(buf)
    assert "policy_loss" in metrics and "value_loss" in metrics and "entropy" in metrics
    for p in agent.net.parameters():
        assert torch.isfinite(p).all()
