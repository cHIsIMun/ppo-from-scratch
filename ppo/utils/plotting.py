from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ppo.trainer import History


def _moving_average(values, window):
    if window <= 1 or len(values) < window:
        return np.asarray(values, dtype=float)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_learning_curves(histories: dict[str, History], out_path: str,
                         window: int = 20, title: str = "PPO learning curves") -> None:
    plt.figure(figsize=(8, 5))
    for label, hist in histories.items():
        plt.plot(_moving_average(hist.returns, window), label=label)
    plt.xlabel("Episode")
    plt.ylabel(f"Return (moving avg, window={window})")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
