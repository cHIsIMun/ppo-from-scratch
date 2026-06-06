from __future__ import annotations
import numpy as np
import torch


class RolloutBuffer:
    """Stores one on-policy rollout and computes advantages/returns."""

    def __init__(self, size: int, obs_dim: int, gamma: float = 0.99,
                 gae_lambda: float = 0.95, use_gae: bool = True):
        self.size = size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.use_gae = use_gae
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)
        self.advantages = np.zeros(size, dtype=np.float32)
        self.returns = np.zeros(size, dtype=np.float32)
        self._ptr = 0

    def add(self, obs, action, log_prob, reward, done, value) -> None:
        i = self._ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.values[i] = value
        self._ptr += 1

    def reset(self) -> None:
        self._ptr = 0

    def compute_returns_and_advantages(self, last_value: float) -> None:
        n = self._ptr
        if self.use_gae:
            adv = 0.0
            for t in reversed(range(n)):
                next_value = last_value if t == n - 1 else self.values[t + 1]
                next_nonterminal = 1.0 - self.dones[t]
                delta = self.rewards[t] + self.gamma * next_value * next_nonterminal - self.values[t]
                adv = delta + self.gamma * self.gae_lambda * next_nonterminal * adv
                self.advantages[t] = adv
            self.returns[:n] = self.advantages[:n] + self.values[:n]
        else:
            ret = last_value
            for t in reversed(range(n)):
                next_nonterminal = 1.0 - self.dones[t]
                ret = self.rewards[t] + self.gamma * ret * next_nonterminal
                self.returns[t] = ret
            self.advantages[:n] = self.returns[:n] - self.values[:n]

    def get_minibatches(self, batch_size: int):
        n = self._ptr
        adv = self.advantages[:n]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            mb = idx[start:start + batch_size]
            yield (
                torch.as_tensor(self.obs[mb]),
                torch.as_tensor(self.actions[mb]),
                torch.as_tensor(self.log_probs[mb]),
                torch.as_tensor(adv[mb], dtype=torch.float32),
                torch.as_tensor(self.returns[mb]),
            )
