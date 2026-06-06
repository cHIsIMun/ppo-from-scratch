import numpy as np
from ppo.utils.seeding import set_global_seed


def test_seed_makes_numpy_deterministic():
    set_global_seed(7)
    a = np.random.rand(3)
    set_global_seed(7)
    b = np.random.rand(3)
    assert np.allclose(a, b)


def test_seed_makes_torch_deterministic():
    import torch
    set_global_seed(7)
    a = torch.rand(3)
    set_global_seed(7)
    b = torch.rand(3)
    assert torch.allclose(a, b)
