from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class History:
    """Per-episode training metrics."""
    returns: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)

    def add(self, episode_return: float, length: int) -> None:
        self.returns.append(episode_return)
        self.lengths.append(length)

    def mean_return(self) -> float:
        return sum(self.returns) / len(self.returns) if self.returns else 0.0


import numpy as np
from ppo.utils.seeding import set_global_seed


class PPOTrainer:
    """On-policy loop: collect a fixed-length rollout, then run a PPO update."""

    def __init__(self, agent, env, buffer, seed: int = 0):
        self.agent = agent
        self.env = env
        self.buffer = buffer
        self.seed = seed

    def train(self, total_steps: int, rollout_len: int) -> History:
        set_global_seed(self.seed)
        history = History()
        state, _ = self.env.reset(seed=self.seed)
        ep_return, ep_len = 0.0, 0
        steps_done = 0
        while steps_done < total_steps:
            self.buffer.reset()
            for _ in range(rollout_len):
                action, log_prob, value = self.agent.act(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                self.buffer.add(state, action, log_prob, reward, done, value)
                state = next_state
                ep_return += reward
                ep_len += 1
                steps_done += 1
                if done:
                    history.add(float(ep_return), ep_len)
                    ep_return, ep_len = 0.0, 0
                    state, _ = self.env.reset(seed=self.seed + steps_done)
            _, _, last_value = self.agent.act(state)
            self.buffer.compute_returns_and_advantages(last_value=last_value)
            self.agent.update(self.buffer)
        return history

    def evaluate(self, num_episodes: int, max_steps: int = 1000) -> float:
        returns = []
        for ep in range(num_episodes):
            state, _ = self.env.reset(seed=10_000 + self.seed + ep)
            total = 0.0
            for _ in range(max_steps):
                action, _, _ = self.agent.act(state)
                state, reward, terminated, truncated, _ = self.env.step(action)
                total += reward
                if terminated or truncated:
                    break
            returns.append(total)
        return sum(returns) / len(returns) if returns else 0.0
