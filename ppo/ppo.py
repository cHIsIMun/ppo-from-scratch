from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from ppo.networks import ActorCritic


def clipped_surrogate(new_log_probs, old_log_probs, advantages, clip_eps, use_clipping):
    """Return the (negative) PPO surrogate objective, i.e. the policy loss."""
    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    if not use_clipping:
        return -unclipped.mean()
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.min(unclipped, clipped).mean()


class PPO:
    """Proximal Policy Optimization (Clip), discrete actions."""

    def __init__(self, obs_dim: int, n_actions: int, lr: float = 3e-4,
                 clip_eps: float = 0.2, epochs: int = 10, minibatch_size: int = 64,
                 value_coef: float = 0.5, entropy_coef: float = 0.01,
                 use_clipping: bool = True, use_entropy: bool = True,
                 hidden: int = 64, max_grad_norm: float = 0.5):
        self.net = ActorCritic(obs_dim, n_actions, hidden)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.use_clipping = use_clipping
        self.use_entropy = use_entropy
        self.max_grad_norm = max_grad_norm

    def act(self, obs):
        obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
        action, log_prob, value = self.net.act(obs_t)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def update(self, buffer) -> dict:
        last = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        for _ in range(self.epochs):
            for obs, actions, old_log_probs, advantages, returns in buffer.get_minibatches(self.minibatch_size):
                new_log_probs, entropy, values = self.net.evaluate(obs, actions)
                policy_loss = clipped_surrogate(new_log_probs, old_log_probs, advantages,
                                                self.clip_eps, self.use_clipping)
                value_loss = F.mse_loss(values, returns)
                ent = entropy.mean()
                loss = policy_loss + self.value_coef * value_loss
                if self.use_entropy:
                    loss = loss - self.entropy_coef * ent
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()
                last = {"policy_loss": float(policy_loss.item()),
                        "value_loss": float(value_loss.item()),
                        "entropy": float(ent.item())}
        return last
