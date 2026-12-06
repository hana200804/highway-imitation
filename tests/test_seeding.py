import random

import numpy as np
import torch

from hwil.seeding import set_seed


def test_same_seed_repeats_python_numpy_and_torch_draws():
    set_seed(42)
    python_draw = random.random()
    numpy_draws = np.random.rand(5)
    torch_draws = torch.rand(5)

    set_seed(42)

    assert random.random() == python_draw
    np.testing.assert_array_equal(np.random.rand(5), numpy_draws)
    assert torch.equal(torch.rand(5), torch_draws)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark
