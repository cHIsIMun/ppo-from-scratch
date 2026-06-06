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
