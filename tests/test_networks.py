import torch
from ppo.networks import ActorCritic


def test_forward_shapes():
    net = ActorCritic(obs_dim=4, n_actions=2)
    obs = torch.zeros(5, 4)
    logits, value = net(obs)
    assert logits.shape == (5, 2)
    assert value.shape == (5,)


def test_act_returns_action_logprob_value():
    net = ActorCritic(obs_dim=4, n_actions=2)
    obs = torch.zeros(4)
    action, log_prob, value = net.act(obs)
    assert int(action) in (0, 1)
    assert torch.isfinite(log_prob)
    assert torch.isfinite(value)


def test_evaluate_shapes():
    net = ActorCritic(obs_dim=4, n_actions=2)
    obs = torch.zeros(6, 4)
    actions = torch.zeros(6, dtype=torch.int64)
    log_probs, entropy, values = net.evaluate(obs, actions)
    assert log_probs.shape == (6,)
    assert entropy.shape == (6,)
    assert values.shape == (6,)
