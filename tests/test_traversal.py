import torch
import big2
import numpy as np

from deepcfr.training.traversal import (
    sample_action,
    store_strategy_sample,
)
from deepcfr.training.reservoir import ReservoirBuffer


def test_traversal():
    # Test deterministic action sampling.
    strategy = torch.tensor([0.0, 1.0, 0.0])
    assert sample_action(strategy) == 1


    # Create a game and obtain a real snapshot.
    game = big2.Game((1 << 52) - 1, 13)
    snapshot = game.snapshot()

    n_actions = len(snapshot[7])

    strategy = torch.full(
        (n_actions,),
        1.0 / n_actions,
        device="cuda",
    )

    memory = ReservoirBuffer(100)

    store_strategy_sample(
        snapshot,
        strategy,
        iteration=1,
        strategy_memory=memory,
    )

    assert len(memory.buffer) == 1

    sample = memory.buffer[0]

    assert sample.observations.shape == (209,)
    assert sample.actions_masks.shape == (n_actions,)
    assert sample.targets.shape == (n_actions,)
    assert sample.iteration == 1

    assert np.isclose(sample.targets.sum(), 1.0)
